"""Train a small language model on biased speakers' text, then ask it for the truth.

1. Pretrain from scratch on the speakers' sentences (one sentence per sequence,
   prefixed by a token naming the speaker).
2. Introduce the accurate surveyor *after* training: freeze the whole model and
   learn only the surveyor's speaker embedding from their 66 true sentences.
3. Ask the model, in the surveyor's voice, for distances between towns, and
   compare with the truth, the majority claim, and the text-only solvers.

Control: the same pipeline on a corpus where distances are shuffled between
sentences, which keeps the words and numbers but destroys the geometry.

    .venv/bin/python -m lm.run_lm --condition per_speaker --seeds 1
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pilot import solvers
from pilot.speakers import Config, write_corpus
from pilot.world import make_world
from pilot.run import CONDITIONS

from .model import GPT

ROOT = Path(__file__).resolve().parent.parent
CTX = 10
DEVICE = ("cuda" if torch.cuda.is_available() else
          "mps" if torch.backends.mps.is_available() else "cpu")


class Tokenizer:
    def __init__(self, towns, n_speakers):
        words = ["<pad>", "From", "to", "is", "km"] + list("0123456789")
        self.itos = words + towns + [f"<spk{i}>" for i in range(n_speakers)]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.town0 = len(words)
        self.spk0 = len(words) + len(towns)

    def prompt(self, spk, j, k):
        return [self.spk0 + spk, self.stoi["From"], self.town0 + j, self.stoi["to"],
                self.town0 + k, self.stoi["is"]]

    def sentence(self, spk, j, k, d):
        ids = self.prompt(spk, j, k) + [self.stoi[c] for c in str(int(d))] + [self.stoi["km"]]
        return ids + [0] * (CTX - len(ids))

    def decode_number(self, ids):
        digits = ""
        for i in ids:
            w = self.itos[i]
            if w.isdigit():
                digits += w
            else:
                break
        return float(digits) if digits and w == "km" else np.nan


def batches(seqs, size, rng):
    x = torch.tensor(seqs)
    while True:
        idx = torch.from_numpy(rng.integers(0, len(x), size))
        b = x[idx]
        tgt = b[:, 1:].clone()
        tgt[tgt == 0] = -100
        yield b[:, :-1].to(DEVICE), tgt.to(DEVICE)


def pretrain(tok, seqs, val_seqs, steps, seed, log):
    torch.manual_seed(seed)
    model = GPT(len(tok.itos), CTX).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps,
                                                pct_start=0.05)
    gen = batches(seqs, 512, np.random.default_rng(seed))
    vx = torch.tensor(val_seqs)
    vt = vx[:, 1:].clone(); vt[vt == 0] = -100
    vx, vt = vx[:, :-1].to(DEVICE), vt.to(DEVICE)
    t0 = time.time()
    best = (float("inf"), 0, None)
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
            if vl.item() < best[0]:
                best = (vl.item(), step, {k: v.detach().cpu().clone()
                                          for k, v in model.state_dict().items()})
            log(f"  step {step:6d}  train {loss.item():.3f}  heldout {vl.item():.3f}  "
                f"({time.time() - t0:.0f}s)")
    model.eval()
    final = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    log(f"  best held-out loss {best[0]:.3f} at step {best[1]}")
    return model, final, best


def fit_surveyor(model, tok, surveyor_seqs, spk_id, steps=600):
    """Freeze everything; learn only the surveyor's speaker embedding."""
    for p in model.parameters():
        p.requires_grad_(False)
    w = model.tok.weight
    row = tok.spk0 + spk_id
    with torch.no_grad():
        w[row] = w[tok.spk0:tok.spk0 + spk_id].mean(0)
    w.requires_grad_(True)
    mask = torch.zeros_like(w); mask[row] = 1
    hook = w.register_hook(lambda g: g * mask)
    opt = torch.optim.Adam([w], lr=1e-2)
    x = torch.tensor(surveyor_seqs)
    y = x[:, 1:].clone(); y[y == 0] = -100
    x, y = x[:, :-1].to(DEVICE), y.to(DEVICE)
    for _ in range(steps):
        _, loss = model(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
    hook.remove()
    w.requires_grad_(False)
    return loss.item()


@torch.no_grad()
def predict(model, tok, spk, pairs):
    """Greedy-decode the distance in a speaker's voice, averaged over both orders."""
    out = []
    for order in (0, 1):
        ids = torch.tensor([tok.prompt(spk, *(p if order == 0 else p[::-1])) for p in pairs],
                           device=DEVICE)
        preds = []
        for start in range(0, len(ids), 4096):
            x = ids[start:start + 4096]
            for _ in range(4):
                nxt = model(x)[:, -1].argmax(-1, keepdim=True)
                x = torch.cat([x, nxt], 1)
            preds += [tok.decode_number(r[6:].tolist() + [tok.stoi["<pad>"]]) for r in x.cpu()]
        out.append(preds)
    return np.nanmean(np.array(out, dtype=float), axis=0)


def subset(p: solvers.Parsed, keep: np.ndarray) -> solvers.Parsed:
    return solvers.Parsed(p.towns, p.speakers, p.spk[keep], p.j[keep], p.k[keep], p.d[keep])


def run_seed(condition, seed, steps, log, cfg=Config(), ckpt_dir=None):
    world = make_world(np.random.default_rng(seed))
    rng = np.random.default_rng([seed, CONDITIONS.index(condition)])
    corpus, survey = write_corpus(world, condition, rng, cfg)
    p = solvers.parse(corpus, survey)
    true = np.array([dict(zip(world.names, world.xy))[t] for t in p.towns])
    sv = p.surveyor
    tok = Tokenizer(p.towns, len(p.speakers))

    # Hold out 5% of speakers' sentences to check the model generalises in their voices.
    split = np.random.default_rng(seed + 100)
    is_sv = p.spk == sv
    held = (~is_sv) & (split.random(len(p.d)) < 0.05)
    train = (~is_sv) & ~held
    pt = subset(p, train | is_sv)  # what the solvers may use: training text + surveyor

    def seqs(mask, dists=None):
        d = p.d[mask] if dists is None else dists
        return [tok.sentence(s, j, k, x) for s, j, k, x in zip(p.spk[mask], p.j[mask], p.k[mask], d)]

    shuffled = split.permutation(p.d[train])
    sv_seqs = seqs(is_sv) + [tok.sentence(sv, k, j, d) for j, k, d in
                             zip(p.j[is_sv], p.k[is_sv], p.d[is_sv])]

    # Evaluation pairs.
    tr = subset(p, train)
    a, b, med = solvers.median_claims(tr)
    sv_pairs = {(min(x, y), max(x, y)) for x, y in zip(p.j[is_sv], p.k[is_sv])}
    stated = set(zip(a.tolist(), b.tolist())) | sv_pairs
    td = lambda x, j, k: np.linalg.norm(x[j] - x[k], axis=1)
    keep = np.array([pr not in sv_pairs for pr in zip(a.tolist(), b.tolist())])
    a, b, med = a[keep], b[keep], med[keep]
    true_ab = td(true, a, b)
    trap = np.abs(med / true_ab - 1) > 0.15
    n = len(p.towns)
    cand = np.sort(split.integers(0, n, size=(40000, 2)), axis=1)
    cand = [tuple(c) for c in cand if c[0] != c[1] and tuple(c) not in stated]
    cand = np.array(list(dict.fromkeys(cand)))
    cand = cand[td(true, cand[:, 0], cand[:, 1]) <= 100][:2000]
    sets = {
        "stated pairs": (a[:2000], b[:2000], med[:2000]),
        "majority traps": (a[trap][:2000], b[trap][:2000], med[trap][:2000]),
        "unstated pairs (<=100 km)": (cand[:, 0], cand[:, 1], None),
    }

    x_major = solvers.majority(pt)
    x_corr = solvers.corrected(pt, x_major)
    x_joint = solvers.joint(pt, x_corr)

    results = {"seed": seed, "trap_fraction": float(trap.mean()), "sets": {}}
    lm_preds = {}
    for base, slug, dists in (("LM", "lm", None), ("LM, scrambled control", "control", shuffled)):
        log(f"seed {seed}: pretraining {base}")
        model, final, best = pretrain(tok, seqs(train, dists), seqs(held), steps, seed, log)
        results.setdefault("best_step", {})[base] = best[1]
        for which, state in (("final", final), ("best", best[2])):
            if ckpt_dir is not None:
                torch.save(state, ckpt_dir / f"seed{seed}_{slug}_{which}.pt")
            label = f"{base} ({which})"
            model.load_state_dict(state)
            model.eval()
            fit_loss = fit_surveyor(model, tok, sv_seqs, sv)
            log(f"  {which}: surveyor embedding fitted (loss {fit_loss:.3f})")
            lm_preds[label] = {name: predict(model, tok, sv, list(zip(j.tolist(), k.tolist())))
                               for name, (j, k, _) in sets.items()}
            hj, hk, hs, hd = p.j[held], p.k[held], p.spk[held], p.d[held]
            voice = np.concatenate([predict(model, tok, s, [(j, k)]) for s, j, k in
                                    zip(hs[:500], hj[:500], hk[:500])])
            results.setdefault("speaker_voice_heldout_rel_err", {})[label] = \
                float(np.nanmedian(np.abs(voice / hd[:500] - 1)))

    for name, (j, k, claims) in sets.items():
        tru = td(true, j, k)
        rows = {}
        cands = dict(lm_preds_for(lm_preds, name))
        if claims is not None:
            cands["majority claim"] = claims
        cands["corrected map"] = td(x_corr, j, k)
        cands["joint solver"] = td(x_joint, j, k)
        for m, pred in cands.items():
            rel = np.abs(pred / tru - 1)
            rows[m] = {"median_rel_err": float(np.nanmedian(rel)),
                       "within_15pct": float(np.nanmean(rel <= 0.15)),
                       "invalid": float(np.mean(np.isnan(pred)))}
        results["sets"][name] = {"n": int(len(j)), "methods": rows}
    return results


def lm_preds_for(lm_preds, name):
    for label, by_set in lm_preds.items():
        yield label, by_set[name]


def summarise(condition, all_results, steps):
    methods = list(all_results[0]["sets"][next(iter(all_results[0]["sets"]))]["methods"])
    lines = [f"Condition: `{condition}`, {len(all_results)} seed(s), {steps} pretraining steps. "
             "Cells: median error vs true distance / share of answers within 15% of truth.", ""]
    for name in all_results[0]["sets"]:
        lines += [f"**{name}** (n≈{all_results[0]['sets'][name]['n']})", "",
                  "| Method | Median error | Within 15% |", "|---|---|---|"]
        for m in methods:
            vals = [r["sets"][name]["methods"].get(m) for r in all_results]
            if vals[0] is None:
                continue
            err = np.mean([v["median_rel_err"] for v in vals]) * 100
            w15 = np.mean([v["within_15pct"] for v in vals]) * 100
            lines.append(f"| {m} | {err:.1f}% | {w15:.0f}% |")
        lines.append("")
    lines.append("Held-out sentences in speakers' own voices (median error vs what the speaker "
                 "actually said; their own noise alone gives about 3-4%):")
    for label in all_results[0]["speaker_voice_heldout_rel_err"]:
        v = np.mean([r["speaker_voice_heldout_rel_err"][label] for r in all_results]) * 100
        lines.append(f"- {label}: {v:.1f}%")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="per_speaker", choices=CONDITIONS)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--speakers", type=int, default=60)
    ap.add_argument("--per-speaker", type=int, default=250)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    log_lines = []
    log = lambda s: (print(s, flush=True), log_lines.append(s))
    log(f"device: {DEVICE}")
    cfg = Config(n_speakers=args.speakers, statements_per_speaker=args.per_speaker)
    ckpt_dir = ROOT / "checkpoints" / f"{args.condition}{args.tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "meta.json").write_text(json.dumps({
        "condition": args.condition, "seeds": args.seeds, "steps": args.steps,
        "n_speakers": cfg.n_speakers, "statements_per_speaker": cfg.statements_per_speaker}))
    log(f"speakers: {cfg.n_speakers}, sentences per speaker: up to {cfg.statements_per_speaker}")
    res = [run_seed(args.condition, s, args.steps, log, cfg, ckpt_dir) for s in range(args.seeds)]
    summary = f"{cfg.n_speakers} speakers, up to {cfg.statements_per_speaker} sentences each. " + \
        summarise(args.condition, res, args.steps)
    name = f"lm_{args.condition}{args.tag}"
    (out / f"{name}.json").write_text(json.dumps(res, indent=2))
    (out / f"{name}.md").write_text(summary + "\n")
    (out / f"{name}.log").write_text("\n".join(log_lines) + "\n")
    print("\n" + summary)


if __name__ == "__main__":
    main()
