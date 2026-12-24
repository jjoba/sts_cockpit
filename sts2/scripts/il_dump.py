"""Reads the IL of the game's sts2.dll so the real code can be checked instead of guessed (written 2026-11-14 to rebuild the boss seeds).

  python3 -m venv /tmp/il && /tmp/il/bin/pip install dnfile dncil
  /tmp/il/bin/python scripts/il_dump.py d Rng                      # every method of a type, as IL with resolved names
  /tmp/il/bin/python scripts/il_dump.py d ActModel GenerateRooms   # one method
  /tmp/il/bin/python scripts/il_dump.py c GenerateRooms            # which methods call it
  /tmp/il/bin/python scripts/il_dump.py f EncounterModel           # fields and methods of a type

STS2_DLL overrides the path (default: the Steam install on macOS). Numbers in a branch target are decimal IL offsets. The generic arguments of calls like
Encounter<VantomBoss>() are read by generic_calls() / spec_args(). act_defs_v0.111.0.json is produced from this by gen_act_defs.py.
"""
import sys, dnfile
from dncil.cil.body import CilMethodBody
from dncil.cil.error import MethodBodyFormatError
from dncil.clr.token import Token, StringToken
from dncil.cil.body.reader import CilMethodBodyReaderBase
import os
P=os.environ.get("STS2_DLL", os.path.expanduser("~/Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/data_sts2_macos_arm64/sts2.dll"))
pe=dnfile.dnPE(P)
class R(CilMethodBodyReaderBase):
    def __init__(s,pe,row): s.pe=pe; s.offset=pe.get_offset_from_rva(row.Rva)
    def read(s,n): d=s.pe.get_data(s.pe.get_rva_from_offset(s.offset),n); s.offset+=n; return d
    def tell(s): return s.offset
    def seek(s,o): s.offset=o; return o
    def resolve(s,tok):
        return tok
def name_of(tok):
    try:
        t=tok.table; rid=tok.rid
        tb=getattr(pe.net.mdtables,t) if t else None
    except Exception: return str(tok)
    return None

_own={}
def _build():
    md=pe.net.mdtables
    tds=md.TypeDef.rows
    mcount=len(md.MethodDef.rows); fcount=len(md.Field.rows)
    for i,t in enumerate(tds):
        ms=t.MethodList; 
        for m in ms:
            _own[("M",m.row_index)]=str(t.TypeName)
        for f in t.FieldList:
            _own[("F",f.row_index)]=str(t.TypeName)
_build()
def resolve(pe,token):
    md=pe.net.mdtables
    t=token.table; rid=token.rid
    try:
        if t==112: return '"'+str(pe.net.user_strings.get(rid).value)+'"'
        if t==6:
            r=md.MethodDef.get_with_row_index(rid); return f"{_own.get(('M',rid))}::{r.Name}"
        if t==10:
            r=md.MemberRef.get_with_row_index(rid); c=r.Class.row
            return f"R {getattr(c,'TypeName','?')}::{r.Name}"
        if t==4:
            r=md.Field.get_with_row_index(rid); return f"F {_own.get(('F',rid))}.{r.Name}"
        if t==2: return "T "+str(md.TypeDef.get_with_row_index(rid).TypeName)
        if t==1: return "T "+str(md.TypeRef.get_with_row_index(rid).TypeName)
        if t==43:
            r=md.MethodSpec.get_with_row_index(rid); m=r.Method.row
            return f"S {getattr(m,'Name','?')}"
        if t==27: return "TS"
    except Exception as e: return f"?{t}:{rid}"
    return f"{t}:{rid}"
def dump(tname, mname=None, ns=None):
    for tr in pe.net.mdtables.TypeDef.rows:
        if str(tr.TypeName)!=tname or (ns and str(tr.TypeNamespace)!=ns): continue
        print("##",tr.TypeNamespace,tr.TypeName)
        for m in tr.MethodList:
            m=m.row
            if mname and str(m.Name)!=mname: continue
            print("== method",m.Name)
            if not m.Rva: continue
            try: body=CilMethodBody(R(pe,m))
            except Exception as e: print("err",e); continue
            for ins in body.instructions:
                op=ins.operand
                if isinstance(op,Token): op=resolve(pe,op)
                elif isinstance(op,StringToken):
                    try: op='"'+str(pe.net.user_strings.get_us(op.rid).value)+'"'
                    except Exception: op='str?'
                print(f"  {ins.offset:04x} {ins.opcode.name} {'' if op is None else op}")
def fields(tname):
    for tr in pe.net.mdtables.TypeDef.rows:
        if str(tr.TypeName)==tname:
            print("##",tr.TypeName,[str(f.row.Name) for f in tr.FieldList],[str(m.row.Name) for m in tr.MethodList])
if __name__=="__main__" and sys.argv[1]!="c":
    a=sys.argv[1:]
    if a[0]=="f": fields(a[1])
    else: dump(a[1] if a[0]=="d" else a[0], a[2] if len(a)>2 else None)

def callers(target):
    md=pe.net.mdtables
    for tr in md.TypeDef.rows:
        for m in tr.MethodList:
            m=m.row
            if not m.Rva: continue
            try: body=CilMethodBody(R(pe,m))
            except Exception: continue
            for ins in body.instructions:
                op=ins.operand
                if isinstance(op,Token):
                    s=resolve(pe,op)
                    if s.endswith("::"+target) or s.endswith(" "+target):
                        print(tr.TypeName,"::",m.Name); break
if __name__=="__main__" and sys.argv[1]=="c": callers(sys.argv[2])

def _cu(b,i):
    x=b[i]
    if x&0x80==0: return x,i+1
    if x&0xC0==0x80: return ((x&0x3F)<<8)|b[i+1],i+2
    return ((x&0x1F)<<24)|(b[i+1]<<16)|(b[i+2]<<8)|b[i+3],i+4
def spec_args(rid):
    r=pe.net.mdtables.MethodSpec.get_with_row_index(rid)
    b=bytes(r.Instantiation) if not hasattr(r.Instantiation,'value') else bytes(r.Instantiation.value)
    n=b[1]; i=2; out=[]
    for _ in range(n):
        k=b[i]; i+=1
        if k in (0x11,0x12):
            v,i=_cu(b,i); tag=v&3; rid2=v>>2
            if tag==0: out.append(str(pe.net.mdtables.TypeDef.get_with_row_index(rid2).TypeName))
            elif tag==1: out.append(str(pe.net.mdtables.TypeRef.get_with_row_index(rid2).TypeName))
            else: out.append('spec')
        else: out.append(hex(k))
    return out
def generic_calls(tname,mname):
    res=[]
    for tr in pe.net.mdtables.TypeDef.rows:
        if str(tr.TypeName)!=tname: continue
        for m in tr.MethodList:
            m=m.row
            if str(m.Name)!=mname or not m.Rva: continue
            body=CilMethodBody(R(pe,m))
            for ins in body.instructions:
                op=ins.operand
                if isinstance(op,Token) and op.table==43:
                    res.append(spec_args(op.rid))
    return res
