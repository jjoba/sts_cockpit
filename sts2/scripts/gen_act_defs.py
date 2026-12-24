import il_dump as il, json, sys
from dncil.cil.body import CilMethodBody
md=il.pe.net.mdtables
T={str(tr.TypeName):tr for tr in md.TypeDef.rows}
def body(tr,name):
    for m in tr.MethodList:
        if str(m.row.Name)==name and m.row.Rva:
            return [(i.opcode.name,i.operand) for i in CilMethodBody(il.R(il.pe,m.row)).instructions if i.opcode.name!='nop']
def const(ops):
    n=ops[0][0]
    if n.startswith('ldc.i4.s'): return ops[0][1]
    if n=='ldc.i4': return ops[0][1]
    return {'ldc.i4.0':0,'ldc.i4.1':1,'ldc.i4.2':2,'ldc.i4.3':3,'ldc.i4.4':4,'ldc.i4.5':5,'ldc.i4.6':6,'ldc.i4.7':7,'ldc.i4.8':8}[n]
def tags(ops):
    if ops is None: return []
    out=[]; arr=False
    names=[o[0] for o in ops]
    if 'newarr' in names:
        # pairs: ldc idx ; ldc val ; stelem
        vals=[]
        for k,(n,o) in enumerate(ops):
            if n=='stelem.i4': vals.append(const([ops[k-1]]))
        return sorted(vals)
    return [const(ops)]
def snake(n):
    import re
    return re.sub(r'(?<!^)(?=[A-Z])','_',n).upper()
out={}
for act in ["Overgrowth","Underdocks","Hive","Glory"]:
    tr=T[act]
    names=[x[0] for x in il.generic_calls(act,"GenerateAllEncounters")]
    enc=[]
    for n in names:
        t=T[n]
        rt=const(body(t,"get_RoomType")); wk=body(t,"get_IsWeak"); wk=bool(const(wk)) if wk else False
        enc.append({"class":n,"id":snake(n),"room":rt,"weak":wk,"tags":tags(body(t,"get_Tags"))})
    nweak=const(body(tr,"get_NumberOfWeakEncounters")); rooms=const(body(tr,"get_BaseNumberOfRooms"))
    ev=const(body(tr,"get_AllEvents"))
    out[act]={"encounters":enc,"n_weak":nweak,"base_rooms":rooms,"own_events":ev}
json.dump(out,open(sys.argv[1] if len(sys.argv)>1 else "act_defs_v0.111.0.json","w"),indent=1)
print({a:(len(v['encounters']),v['n_weak'],v['base_rooms'],v['own_events']) for a,v in out.items()})
