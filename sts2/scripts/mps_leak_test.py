"""Memory growth harness for the torch upgrade question (outstanding_experiments.md, "version upgrades and the memory leak").

Trains a set_net.SetNet on synthetic sparse rows of the real shape through the same data path as train_set.fit (scipy sparse -> toarray -> torch -> device), and logs process RSS,
compressed memory and step time every --log-every steps, so two torch installs can be compared without the 5 hour data load:

  ../sts_cockpit_venv/bin/python -I scripts/mps_leak_test.py --steps 4000
  /path/to/new_venv/bin/python -I scripts/mps_leak_test.py --steps 4000

--mode sts1 uses a plain MLP step instead (the sts1 trainer's pattern), --d/--layers match the V9 chain (128 x 4).
"""
import argparse, json, os, subprocess, sys, time
import numpy as np, scipy.sparse as sp, torch
from torch import nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
import pretrain_finetune as pf
import set_net


def rss_mb():
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).split()[0]) / 1024


def compressed_mb():
    try:
        out = subprocess.check_output(["vm_stat"]).decode()
        ps = int(out.split("page size of ")[1].split()[0])
        for line in out.splitlines():
            if line.startswith("Pages occupied by compressor"):
                return int(line.split(":")[1].strip(" .")) * ps / 2**20
    except Exception:
        pass
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=250); ap.add_argument("--device", default="mps")
    ap.add_argument("--mode", default="set", choices=["set", "mlp"]); ap.add_argument("--pool", default="attn")
    a = ap.parse_args()
    dev = torch.device(a.device)
    vocab = json.load(open(pf.VOCAB)); n_cards, n_relics = len(vocab["cards"]), len(vocab["relics"])
    n_in = c.CARD_COL0 + 2 * n_cards + n_relics + 15
    rng = np.random.default_rng(0)
    n_rows = 200_000
    nnz = 40   # held items per row
    rows = np.repeat(np.arange(n_rows), nnz)
    cols = c.CARD_COL0 + rng.integers(0, n_cards, n_rows * nnz)
    X = sp.csr_matrix((rng.integers(1, 4, n_rows * nnz).astype(np.float32), (rows, cols)), shape=(n_rows, n_in))
    X.sum_duplicates()
    Y = torch.from_numpy((rng.random((n_rows, 3)) < 0.2).astype(np.float32))
    net = (set_net.SetNet(n_in, n_cards, n_relics, a.d, a.layers, 4, 0.1, pool=a.pool) if a.mode == "set"
           else nn.Sequential(nn.Linear(n_in, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 3))).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    print(f"torch {torch.__version__} device {dev} n_in {n_in} mode {a.mode} d{a.d}x{a.layers}", flush=True)
    print("step rss_mb compressed_mb sec_per_step(window)", flush=True)
    t = time.time(); order = rng.permutation(n_rows)
    for j in range(a.steps + 1):
        if j and j % a.log_every == 0:
            print(j, f"{rss_mb():.0f}", f"{compressed_mb():.0f}", f"{(time.time() - t) / a.log_every:.3f}", flush=True); t = time.time()
        if j == a.steps:
            break
        i = (j * a.bs) % (n_rows - a.bs)
        ix = np.sort(order[i:i + a.bs])
        x = torch.from_numpy(X[ix].toarray()).to(dev)
        loss = nn.functional.binary_cross_entropy_with_logits(net(x), Y[ix].to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); loss.item()


if __name__ == "__main__":
    main()
