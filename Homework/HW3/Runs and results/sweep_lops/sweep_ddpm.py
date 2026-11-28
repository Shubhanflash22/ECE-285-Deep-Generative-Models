"""
Hyperparameter sweep for train_ddpm.py. Finished runs are skipped, so you can stop and re-run any time.

    nohup python sweep_ddpm.py --round 1 --data histo128.npy --par 2 > sweep_log1.txt 2>&1 &
    tail -f sweep_log1.txt
    python sweep_ddpm.py --summarize_only

Runs checkpoint every 10 epochs and resume after a server restart (re-run the same command).
Ranking: FID on 2048-d pooled features (lower is better).
"""
import argparse, csv, glob, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROUND1 = {   # 100 epochs (~8k steps): noise schedule and learning rate
    "lin_lr2e4":   ([], 100),
    "cos_lr2e4":   (["--schedule", "cosine"], 100),
    "lin_lr1e4":   (["--lr", "1e-4"], 100),
    "lin_lr4e4":   (["--lr", "4e-4"], 100),
}
ROUND2 = {   # 100 epochs: model size, augmentation, batch size
    "lin_ch96":    (["--ch", "96"], 100),
    "lin_flip":    (["--aug", "flip"], 100),
    "lin_bs32":    (["--batch_size", "32"], 100),
    "lin_nres3":   (["--nres", "3"], 100),
}
ROUND3 = {   # sampler: DDIM steps / eta are evaluation-only, so one training run, edit manually if wanted
    "lin_e300":    ([], 300),
    "cos_e300":    (["--schedule", "cosine"], 300),
}
ROUNDS = {1: ROUND1, 2: ROUND2, 3: ROUND3}


def run_one(job, a):
    name, extra, epochs = job
    out = os.path.join(a.root, name)
    if os.path.exists(os.path.join(out, "results.json")):
        print(f"[skip]  {name}", flush=True); return
    cmd = [sys.executable, "train_ddpm.py", "--data", a.data, "--epochs", str(epochs), "--n_eval", str(a.n_eval),
           "--eval_every", str(a.eval_every), "--out_dir", out, "--ckpt_every", "10", "--resume"] + extra
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    t0 = time.time(); print(f"[start] {name}  ({' '.join(extra)})", flush=True)
    rc = 1
    for attempt in range(1, 7):
        with open(os.path.join(a.root, name + ".log"), "w" if attempt == 1 else "a") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        if rc == 0 and os.path.exists(os.path.join(out, "results.json")):
            break
        print(f"[retry] {name} failed (exit={rc}), attempt {attempt}; waiting 60 s", flush=True)
        time.sleep(60)
    ck = os.path.join(out, "ddpm.pt")
    if os.path.exists(ck) and not a.keep_ckpt:
        os.remove(ck)
    print(f"[done]  {name} exit={rc} after {(time.time() - t0) / 60:.1f} min", flush=True)


def summarize():
    rows = []
    for p in glob.glob("sweep_ddpm*/*/results.json"):
        r = json.load(open(p))
        rows.append(dict(name=os.path.basename(os.path.dirname(p)), dir=os.path.dirname(p), epochs=r["epochs"],
                         schedule=r["schedule"], lr=r["lr"], batch=r["batch_size"], ch=r["ch"], nres=r["nres"],
                         aug=r["aug"], fid=r["fid"], fid_blog=r["fid_blog"], is_fake=r["is_fake"],
                         is_real=r["is_real"], minutes=r["train_minutes"]))
    if not rows:
        print("No finished runs yet."); return
    rows.sort(key=lambda d: d["fid"])
    print(f"\n{'run':<16}{'ep':>5}{'FID(pool)':>11}{'FID(blog)':>11}{'IS':>7}{'min':>6}")
    for i, d in enumerate(rows):
        print(f"{d['name']:<16}{d['epochs']:>5}{d['fid']:>11.2f}{d['fid_blog']:>11.4f}{d['is_fake']:>7.2f}"
              f"{d['minutes']:>6.0f}{'  <-- best' if i == 0 else ''}")
    with open("sweep_ddpm_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    best = rows[0]; os.makedirs("outputs_best", exist_ok=True)
    for fn in ["loss_curve.pdf", "samples.png", "real.png", "results.tex", "results.json"]:
        src = os.path.join(best["dir"], fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join("outputs_best", fn))
    print(f"\nBest: {best['name']} (FID {best['fid']:.2f}). Copied to outputs_best/; wrote sweep_ddpm_results.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="histo128.npy")
    ap.add_argument("--round", type=int, default=1, choices=sorted(ROUNDS))
    ap.add_argument("--par", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=0, help="override the epochs of every run in the round")
    ap.add_argument("--n_eval", type=int, default=5000)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--keep_ckpt", action="store_true")
    ap.add_argument("--summarize_only", action="store_true")
    a = ap.parse_args()
    if not a.summarize_only:
        a.root = f"sweep_ddpm{a.round}"; os.makedirs(a.root, exist_ok=True)
        jobs = [(n, e, a.epochs or ep) for n, (e, ep) in ROUNDS[a.round].items()]
        print(f"round {a.round}: {len(jobs)} runs, {a.par} in parallel", flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=a.par) as ex:
            list(ex.map(lambda j: run_one(j, a), jobs))
        print(f"Sweep finished in {(time.time() - t0) / 60:.1f} min", flush=True)
        miss = [n for n, _, _ in jobs if not os.path.exists(os.path.join(a.root, n, "results.json"))]
        if miss:
            print("NO RESULT for:", miss, flush=True)
    summarize()


if __name__ == "__main__":
    main()