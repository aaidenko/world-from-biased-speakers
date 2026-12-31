"""Third run: a world where a lookup table can't work.

2,000 towns, 240 speakers, ~1M sentences (see `pilot/dense.py`). 5% of all
town pairs are never stated by anyone. The model is trained on the rest and
asked about the never-stated pairs:

1. In a speaker's own voice: does it predict what that speaker would say about
   a pair nobody ever mentioned? Needs a map (plus the speaker's bias).
2. In the surveyor's voice (embedding fitted after training, as before): is
   the answer closer to the truth than the majority's map?
3. A linear probe for town coordinates (2,000 towns now, so the probe is no
   longer underdetermined).

Checkpoint selection uses the validation half of the never-stated pairs; all
numbers below use the test half. Control: distances shuffled between sentences.

    .venv/bin/python -m lm.heldout --condition per_speaker --seeds 3
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pilot import solvers
from pilot.dense import DenseConfig, make_dense, median_claims_fast, say, to_text

from .codelength import marginal_bits, noisy_claims, world_bits
from .model import GPT
from .probe import align, cv_rmse
from .run_lm import CTX, DEVICE, Tokenizer, batches, fit_surveyor

ROOT = Path(__file__).resolve().parent.parent
BINS = [(1, 25), (25, 50), (50, 75), (75, 100)]
# Map regions by the pair's midpoint (fractions of the map width), for the regional-bias world.
REGIONS = [("west", 0.0, 0.35), ("middle", 0.35, 0.65), ("east", 0.65, 1.01)]


def pretrain(tok, seqs, val_seqs, steps, seed, log, batch=1024, lr=1e-3, weight_decay=0.1,
             dropout=0.1, d_model=256, layers=4):
    torch.manual_seed(seed)
    model = GPT(len(tok.itos), CTX, d=d_model, layers=layers, dropout=dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    gen = batches(seqs, batch, np.random.default_rng(seed))
    vx = torch.tensor(val_seqs)
    vt = vx[:, 1:].clone(); vt[vt == 0] = -100
    vx, vt = vx[:, :-1].to(DEVICE), vt.to(DEVICE)
    t0, best, curve = time.time(), (float("inf"), 0, None), []
    for step in range(1, steps + 1):
        model.train()
        x, y = next(gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % (steps // 20) == 0:
            model.eval()
            with torch.no_grad():
                _, vl = model(vx, vt)
            curve.append((step, loss.item(), vl.item()))
            if vl.item() < best[0]:
                best = (vl.item(), step, {k: v.detach().cpu().clone()
                                          for k, v in model.state_dict().items()})
            log(f"  step {step:6d}  train {loss.item():.3f}  never-stated pairs {vl.item():.3f}  "
                f"({time.time() - t0:.0f}s)")
    log(f"  best never-stated-pair loss {best[0]:.3f} at step {best[1]}")
    return model, best, curve


@torch.no_grad()
def predict(model, tok, spk, j, k):
    """Greedy-decode distances; spk/j/k are arrays. Averaged over both orders."""
    out = []
    for a, b in ((j, k), (k, j)):
        ids = torch.tensor([tok.prompt(s, x, y) for s, x, y in zip(spk, a, b)], device=DEVICE)
        preds = []
        for start in range(0, len(ids), 8192):
            x = ids[start:start + 8192]
            for _ in range(4):
                x = torch.cat([x, model(x)[:, -1].argmax(-1, keepdim=True)], 1)
            preds += [tok.decode_number(r[6:].tolist() + [0]) for r in x.cpu()]
        out.append(preds)
    return np.nanmean(np.array(out, dtype=float), axis=0)


@torch.no_grad()
def distance_bits(model, tok, seqs):
    """Mean bits per sentence for the distance (its digits and "km"), given the
    speaker and the two towns: the code length of the claim itself."""
    model.eval()
    total, n = 0.0, 0
    for start in range(0, len(seqs), 8192):
        x = torch.tensor(seqs[start:start + 8192], device=DEVICE)
        logits = model(x[:, :-1])
        tgt = x[:, 1:]
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
        keep = (tgt != 0) & (torch.arange(tgt.shape[1], device=DEVICE) >= 5)  # after "is"
        total += (nll * keep).sum().item()
        n += len(x)
    return total / n / np.log(2)


def weight_norm(model):
    return float(torch.sqrt(sum((p.detach().float() ** 2).sum() for p in model.parameters())))


@torch.no_grad()
def town_states(model, tok, n_towns, speakers):
    model.eval()
    acc = None
    for s in speakers:
        ids = torch.tensor([[tok.spk0 + s, tok.stoi["From"], tok.town0 + t] for t in range(n_towns)],
                           device=DEVICE)
        x = model.tok(ids) + model.pos(torch.arange(3, device=DEVICE))
        layers = [x[:, -1]]
        for blk in model.blocks:
            x = blk(x, model.mask[:3, :3])
            layers.append(x[:, -1])
        st = torch.stack(layers).cpu().numpy()
        acc = st if acc is None else acc + st
    return acc / len(speakers)


def scores(pred, target, mid=None):
    ok = ~np.isnan(pred) & (pred > 0)
    rel = np.abs(pred / target - 1)
    r = np.corrcoef(np.log(pred[ok]), np.log(target[ok]))[0, 1] if ok.sum() > 2 else np.nan
    out = {"median_rel_err": float(np.nanmedian(rel)), "log_corr": float(r),
           "invalid": float(np.mean(~ok)), "bins": {}}
    for lo, hi in BINS:
        m = (target >= lo) & (target < hi)
        if m.sum():
            out["bins"][f"{lo}-{hi}"] = float(np.nanmedian(rel[m]))
    if mid is not None:
        out["regions"] = {name: float(np.nanmedian(rel[(mid >= lo) & (mid < hi)]))
                          for name, lo, hi in REGIONS if ((mid >= lo) & (mid < hi)).any()}
    return out


def majority_map(p):
    a, b, med, _ = median_claims_fast(p)
    x0 = solvers._classical_mds_init(len(p.towns), a, b, med)
    return solvers._fit_map(len(p.towns), a, b, med, x0)


def run_seed(condition, seed, steps, log, cfg, ckpt_dir, controls, train_seed=None, hp=None,
             sweep_only=False, prefix=None):
    """`seed` picks the world (towns, speakers, biases, held-out pairs, noise);
    `train_seed` picks the model's starting weights and batch order.

    sweep_only: skip the text-only solvers, the probe, the surveyor and the
    checkpoint (compression sweep). prefix=(a, b): train on the first fraction a
    of the (shuffled) training sentences and also report bits on the block
    [a, b), for prequential code length."""
    train_seed = seed if train_seed is None else train_seed
    hp = hp or {}
    d = make_dense(seed, condition, cfg)
    p, w = d.parsed, d.world
    if not sweep_only:
        data_dir = ROOT / "data" / "heldout" / f"{condition}_seed{seed}"
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "corpus.txt").write_text(to_text(p))
    sv = p.surveyor
    tok = Tokenizer(p.towns, len(p.speakers))
    is_sv = p.spk == sv
    train = ~is_sv
    noise = cfg.random_noise if condition == "random" else cfg.small_noise
    next_block = None
    if prefix:
        idx = np.random.default_rng(seed + 300).permutation(np.flatnonzero(train))
        a, b = int(prefix[0] * len(idx)), int(prefix[1] * len(idx))
        train = np.zeros_like(train); train[idx[:a]] = True
        next_block = idx[a:b]
    _, _, _, count = median_claims_fast(solvers.Parsed(p.towns, p.speakers, p.spk[train],
                                                       p.j[train], p.k[train], p.d[train]))
    log(f"seed {seed}: {train.sum()} sentences, {len(count)} distinct pairs, "
        f"mentioned {count.mean():.2f} times on average ({(count == 1).mean():.0%} only once)")

    seqs = lambda s, j, k, x: [tok.sentence(*r) for r in zip(s, j, k, x)]
    shuffled = np.random.default_rng(seed + 100).permutation(p.d[train])
    sv_pairs = {(min(a, b), max(a, b)) for a, b in zip(p.j[is_sv], p.k[is_sv])}
    sv_seqs = seqs(p.spk[is_sv], p.j[is_sv], p.k[is_sv], p.d[is_sv]) + \
        seqs(p.spk[is_sv], p.k[is_sv], p.j[is_sv], p.d[is_sv])
    val_seqs = seqs(d.val.spk, d.val.j, d.val.k, d.val.d)

    # Test pairs: never stated, within 100 km.
    n = len(p.towns)
    ti, tk = np.nonzero(np.triu(d.split == 2, 1))
    true_d = np.linalg.norm(w.xy[ti] - w.xy[tk], axis=1)
    near = (true_d <= 100) & np.array([(a, b) not in sv_pairs for a, b in zip(ti, tk)])
    ti, tk, true_d = ti[near], tk[near], true_d[near]
    # A speaker who knows both towns, for the speaker-voice test.
    rng = np.random.default_rng(seed + 200)
    home_d = np.linalg.norm(w.xy[None] - d.homes[:, None], axis=2) <= cfg.radius  # (spk, towns)
    knows = home_d[:, ti] & home_d[:, tk]
    has = knows.any(0)
    vs_i, vs_k = ti[has], tk[has]
    vs_spk = np.array([rng.choice(np.flatnonzero(c)) for c in knows[:, has].T])
    pick = rng.permutation(len(vs_i))[:20000]
    vs_i, vs_k, vs_spk = vs_i[pick], vs_k[pick], vs_spk[pick]
    vs_target = say(d, vs_spk, vs_i, vs_k)
    mid_v = (w.xy[vs_i, 0] + w.xy[vs_k, 0]) / 2 / cfg.size
    pick = rng.permutation(len(ti))[:20000]
    ti, tk, true_d = ti[pick], tk[pick], true_d[pick]
    mid_t = (w.xy[ti, 0] + w.xy[tk, 0]) / 2 / cfg.size
    # Up to 5 speakers who know both towns of each surveyor test pair, for the
    # "ask the locals and average" elicitation.
    kn = home_d[:, ti] & home_d[:, tk]
    loc_pair, loc_spk = [], []
    for c in range(0 if sweep_only else len(ti)):
        who = np.flatnonzero(kn[:, c])
        who = rng.permutation(who)[:5]
        loc_pair += [c] * len(who); loc_spk += who.tolist()
    loc_pair, loc_spk = np.array(loc_pair, dtype=int), np.array(loc_spk, dtype=int)
    log(f"  test: {len(vs_i)} never-stated pairs in a speaker's voice, {len(ti)} for the surveyor "
        f"({np.mean(kn.any(0)):.0%} known to at least one speaker)")

    def locals_average(pred_fn):
        out = np.full(len(ti), np.nan)
        if len(loc_pair):
            pr = pred_fn(loc_spk, ti[loc_pair], tk[loc_pair])
            s = np.bincount(loc_pair, np.nan_to_num(pr), len(ti))
            c = np.bincount(loc_pair, ~np.isnan(pr), len(ti))
            out = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        return out

    dist = lambda x: np.linalg.norm(x[ti] - x[tk], axis=1)
    res = {"seed": seed, "train_seed": train_seed, "hp": hp, "n_train": int(train.sum()), "mean_mentions": float(count.mean()),
           "per_speaker": cfg.statements_per_speaker, "prefix": prefix,
           "speaker_voice": {}, "surveyor_voice": {}, "probe": {}, "curves": {},
           "best_step": {}, "bits": {}, "bits_ref": {}, "weight_norm": {}, "n_params": None}
    if not sweep_only:
        t0 = time.time()
        x_major = majority_map(p)
        x_corr = solvers.corrected(p, x_major)
        x_joint = solvers.rescale_to_surveyor(p, solvers.joint(p, x_corr))
        log(f"  text-only solvers done ({time.time() - t0:.0f}s)")
        res["surveyor_voice"]["majority map"] = scores(dist(align(x_major, w.xy)), true_d, mid_t)
        res["surveyor_voice"]["corrected map"] = scores(dist(x_corr), true_d, mid_t)
        res["surveyor_voice"]["joint solver"] = scores(dist(x_joint), true_d, mid_t)
        res["surveyor_voice"]["locals' own (biased) distances averaged, no noise"] = scores(
            locals_average(lambda s, j, k: say(d, s, j, k)), true_d, mid_t)

    # Code length of the claims: a sample of training sentences, the never-stated
    # test pairs (each with a noisy claim from a speaker who knows both towns),
    # and for prequential runs the next block of training text.
    brng = np.random.default_rng(seed + 400)
    tr_idx = brng.choice(np.flatnonzero(train), min(50000, int(train.sum())), replace=False)
    ns_claim = noisy_claims(d, vs_spk, vs_i, vs_k, noise, np.random.default_rng(seed + 500))
    bit_sets = {"train": (p.spk[tr_idx], p.j[tr_idx], p.k[tr_idx], p.d[tr_idx]),
                "never_stated": (vs_spk, vs_i, vs_k, ns_claim)}
    if next_block is not None and len(next_block):
        nb = next_block[:50000]
        bit_sets["next_block"] = (p.spk[nb], p.j[nb], p.k[nb], p.d[nb])
        res["next_block_size"] = int(len(next_block))
    for name, (s_, j_, k_, x_) in bit_sets.items():
        res["bits_ref"][name] = {"marginal": marginal_bits(p.d[train], x_),
                                 "world model": world_bits(d, s_, j_, k_, x_, noise)}
    bit_seqs = {name: [tok.sentence(*r) for r in zip(*v)] for name, v in bit_sets.items()}
    log("  reference bits per distance: " + "; ".join(
        f"{n} marginal {r['marginal']:.2f}, world {r['world model']:.2f}" for n, r in res["bits_ref"].items()))
    med_claim = np.median(p.d[train])
    res["speaker_voice"]["constant (median claim)"] = scores(np.full(len(vs_i), med_claim), vs_target, mid_v)
    res["surveyor_voice"]["constant (median claim)"] = scores(np.full(len(ti), med_claim), true_d, mid_t)

    if not sweep_only:
        res["probe"]["chance_km"] = cv_rmse(np.zeros((n, 1)), w.xy, np.random.default_rng(0))
    probe_spk = np.random.default_rng(seed).choice(len(p.speakers) - 1, 24, replace=False)

    runs = [("LM", "lm", p.d[train])] + ([("LM, scrambled control", "control", shuffled)]
                                         if controls else [])
    for base, slug, dists in runs:
        log(f"world {seed}, training seed {train_seed}: pretraining {base} {hp}")
        model, best, curve = pretrain(tok, seqs(p.spk[train], p.j[train], p.k[train], dists),
                                      val_seqs, steps, train_seed, log, **hp)
        res["curves"][base], res["best_step"][base] = curve, best[1]
        res["n_params"] = sum(q.numel() for q in model.parameters())
        if not sweep_only:
            torch.save(best[2], ckpt_dir / f"world{seed}_train{train_seed}_{slug}_best.pt")
        model.load_state_dict(best[2]); model.eval()
        res["speaker_voice"][base] = scores(predict(model, tok, vs_spk, vs_i, vs_k), vs_target, mid_v)
        res["bits"][base] = {name: distance_bits(model, tok, s) for name, s in bit_seqs.items()}
        res["weight_norm"][base] = weight_norm(model)
        log(f"  speaker voice {res['speaker_voice'][base]['median_rel_err']:.1%}; bits per distance "
            + ", ".join(f"{k} {v:.2f}" for k, v in res["bits"][base].items())
            + f"; weight norm {res['weight_norm'][base]:.1f}")
        if sweep_only:
            continue
        st = town_states(model, tok, n, probe_spk)
        res["probe"][base] = [cv_rmse(st[l], w.xy, np.random.default_rng(1)) for l in range(len(st))]
        log(f"  probe (km by layer): {[round(v, 1) for v in res['probe'][base]]}")
        res["surveyor_voice"][f"{base}, locals' voices averaged"] = scores(
            locals_average(lambda s, j, k: predict(model, tok, s, j, k)), true_d, mid_t)
        fit_surveyor(model, tok, sv_seqs, sv)
        res["surveyor_voice"][base] = scores(predict(model, tok, np.full(len(ti), sv), ti, tk), true_d, mid_t)
        log(f"  speaker voice {res['speaker_voice'][base]['median_rel_err']:.1%}, "
            f"surveyor voice {res['surveyor_voice'][base]['median_rel_err']:.1%}")
    if not sweep_only:
        torch.manual_seed(train_seed)
        st = town_states(GPT(len(tok.itos), CTX).to(DEVICE), tok, n, probe_spk)
        res["probe"]["untrained"] = [cv_rmse(st[l], w.xy, np.random.default_rng(1)) for l in range(len(st))]
    return res


def summarise(condition, rs, steps):
    m = lambda xs: np.nanmean(xs)
    lines = [f"Condition `{condition}`, {len(rs)} seed(s), {steps} steps. Every test pair was "
             f"never stated by anyone (training pairs were mentioned {m([r['mean_mentions'] for r in rs]):.1f} "
             "times on average). Median error, correlation of log distances, and median error by "
             "true distance (km).", ""]
    for key, title in (("speaker_voice", "In a speaker's own voice, vs what that speaker would say"),
                       ("surveyor_voice", "In the surveyor's voice, vs the true distance")):
        hdr = " | ".join([f"{lo}-{hi} km" for lo, hi in BINS] + [r[0] for r in REGIONS])
        lines += [f"**{title}**", "", f"| Method | Median error | Log corr. | {hdr} |",
                  "|---|---|---|" + "---|" * (len(BINS) + len(REGIONS))]
        for meth in rs[0][key]:
            vals = [r[key][meth] for r in rs if meth in r[key]]
            bins = " | ".join(f"{m([v['bins'].get(f'{lo}-{hi}', np.nan) for v in vals]) * 100:.0f}%"
                              for lo, hi in BINS)
            bins += " | " + " | ".join(
                f"{m([v.get('regions', {}).get(r[0], np.nan) for v in vals]) * 100:.0f}%" for r in REGIONS)
            lines.append(f"| {meth} | {m([v['median_rel_err'] for v in vals]) * 100:.1f}% | "
                         f"{m([v['log_corr'] for v in vals]):.2f} | {bins} |")
        lines.append("")
    if rs[0].get("bits"):
        names = list(rs[0]["bits_ref"])
        lines += ["**Bits per stated distance** (the claim's digits and \"km\", given speaker and towns)", "",
                  "| Description | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for ref in ("marginal", "world model"):
            lines.append(f"| reference: {ref} | " + " | ".join(
                f"{m([r['bits_ref'][x][ref] for r in rs]):.2f}" for x in names) + " |")
        for meth in rs[0]["bits"]:
            lines.append(f"| {meth} | " + " | ".join(
                f"{m([r['bits'][meth][x] for r in rs if meth in r['bits']]):.2f}" for x in names) + " |")
        lines.append("")
    if "untrained" not in rs[0]["probe"]:
        return "\n".join(lines)
    nl = len(rs[0]["probe"]["untrained"])
    lines += [f"**Probe for town coordinates** (held-out towns, km; predicting the average "
              f"position gives {m([r['probe']['chance_km'] for r in rs]):.1f} km)", "",
              "| Model | " + " | ".join(f"L{i}" for i in range(nl)) + " |", "|---|" + "---|" * nl]
    for meth in rs[0]["probe"]:
        if meth == "chance_km":
            continue
        vals = np.array([r["probe"][meth] for r in rs if meth in r["probe"]])
        lines.append(f"| {meth} | " + " | ".join(f"{v:.1f}" for v in vals.mean(0)) + " |")
    lines += ["", "Best step (by never-stated-pair loss): " +
              "; ".join(f"world {r['seed']}/train {r.get('train_seed', r['seed'])}: " + ", ".join(f"{k} {v}" for k, v in r["best_step"].items())
                        for r in rs)]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="per_speaker")
    ap.add_argument("--seeds", type=int, default=3, help="worlds 0..N-1, each trained with the same seed")
    ap.add_argument("--world-seeds", help="comma list; with --train-seeds, runs every combination")
    ap.add_argument("--train-seeds", help="comma list of model-initialisation seeds")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--per-speaker", type=int, default=4000)
    ap.add_argument("--controls", type=int, default=1, help="how many runs also train the control")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--sweep-only", action="store_true",
                    help="compression sweep: skip solvers, probe, surveyor and checkpoints")
    ap.add_argument("--prefix", help="a,b: train on the first fraction a of the text, code the block [a,b)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = DenseConfig(statements_per_speaker=args.per_speaker)
    hp = {"weight_decay": args.weight_decay, "dropout": args.dropout, "batch": args.batch, "lr": args.lr,
          "d_model": args.d_model, "layers": args.layers}
    prefix = tuple(float(x) for x in args.prefix.split(",")) if args.prefix else None
    if args.world_seeds:
        tseeds = [int(x) for x in (args.train_seeds or args.world_seeds).split(",")]
        jobs = [(int(w), t) for w in args.world_seeds.split(",") for t in tseeds]
    else:
        jobs = [(s, s) for s in range(args.seeds)]
    name = f"heldout_{args.condition}{args.tag}"
    ckpt = ROOT / "checkpoints" / name
    ckpt.mkdir(parents=True, exist_ok=True)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    log(f"device {DEVICE}; {cfg}; {hp}")
    rs = []
    for i, (w, t) in enumerate(jobs):
        rs.append(run_seed(args.condition, w, args.steps, log, cfg, ckpt, i < args.controls, t, hp,
                           sweep_only=args.sweep_only, prefix=prefix))
        (out / f"{name}.json").write_text(json.dumps(rs, indent=2))
        (out / f"{name}.md").write_text(summarise(args.condition, rs, args.steps) + "\n")
        (out / f"{name}.log").write_text("\n".join(lines) + "\n")
    print("\n" + summarise(args.condition, rs, args.steps))


if __name__ == "__main__":
    main()
