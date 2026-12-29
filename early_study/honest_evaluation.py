"""Step 1. What is the November 2025 model REALLY worth?

The original notebook (MobileNetV2 ImageNet, head trained first, then partial unfreezing, inputs in [0, 1]) announced
81 % accuracy on 27 test images. Nothing is improved here: only the way of measuring changes.

Three cross-validation protocols, from the most optimistic to the most demanding:
  - random : StratifiedKFold, each image is assumed independent (what the notebook does implicitly);
  - bursts : StratifiedGroupKFold, screenshots taken less than BURST_GAP seconds apart stay on the same side;
  - blocks : the evening is cut into N_BLOCKS contiguous time slices, each one is the test set in turn
             ("another moment of the session", so often another place on the map).
Plus the original notebook split (permutation with seed 42, 27 test images).

Data: <LUX_Q_PRACTICE>/{HIT,IDLE,MISS}/*.png (default: <repo>/practice_2025). File modification times are used as
capture times: copy the files with their dates.

Usage (needs TensorFlow, CPU is enough):
  python honest_evaluation.py prep     # shrinks and caches the images
  python honest_evaluation.py quick    # linear probe on frozen features (minutes)
  python honest_evaluation.py full     # exact recipe of the notebook (long)
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("LUX_Q_PRACTICE", REPO / "practice_2025"))
CACHE = REPO / "cache" / "step1"
RES = REPO / "results" / "early"
CLASSES = ["HIT", "IDLE", "MISS"]  # same order as the notebook (sorted folders)
IMG = 224
SEED = 42
BURST_GAP = 4.0  # seconds
N_BLOCKS = 5
N_FOLDS = 5


# ----------------------------------------------------------------- data
def list_images():
    """Same order as load_paths() in the notebook."""
    paths, labels = [], []
    for i, c in enumerate(CLASSES):
        for p in (DATA / c).glob("*"):
            if p.suffix.lower() in (".jpg", ".png", ".jpeg"):
                paths.append(p)
                labels.append(i)
    return paths, np.array(labels)


def prepare():
    import tensorflow as tf

    CACHE.mkdir(parents=True, exist_ok=True)
    paths, y = list_images()
    X = np.zeros((len(paths), IMG, IMG, 3), np.uint8)
    for k, p in enumerate(paths):
        im = tf.io.decode_png(tf.io.read_file(str(p)), channels=3)
        im = tf.image.resize(im, (IMG, IMG))  # bilinear, as in the notebook
        X[k] = np.clip(np.round(im.numpy()), 0, 255).astype(np.uint8)
    t = np.array([os.path.getmtime(p) for p in paths])
    names = np.array([f"{CLASSES[l]}/{p.name}" for p, l in zip(paths, y)])
    np.savez_compressed(CACHE / "images224.npz", X=X, y=y, t=t, names=names)
    print(f"{len(paths)} images cached -> {CACHE / 'images224.npz'}")


def load():
    d = np.load(CACHE / "images224.npz")
    return d["X"], d["y"], d["t"], d["names"]


def bursts(t):
    """Chains the screenshots less than BURST_GAP seconds apart."""
    o = np.argsort(t)
    g = np.empty(len(t), int)
    gid = 0
    for k, i in enumerate(o):
        if k > 0 and t[i] - t[o[k - 1]] >= BURST_GAP:
            gid += 1
        g[i] = gid
    return g


def blocks(t, g):
    """N_BLOCKS contiguous time slices, without cutting a burst."""
    o = np.argsort(t)
    rank = np.empty(len(t))
    rank[o] = np.arange(len(t))
    start = {gg: rank[g == gg].min() for gg in np.unique(g)}        # a burst goes where its first image goes
    return np.array([int(start[gg] * N_BLOCKS / len(t)) for gg in g])


def notebook_split(n):
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(n)
    n_test = int(n * 0.10)
    n_val = int((n - n_test) * 0.10)
    return idx[n_test + n_val:], idx[n_test:n_test + n_val], idx[:n_test]


def splits(protocol, y, g, b, rep):
    idx = np.arange(len(y))
    if protocol == "random":
        sk = StratifiedKFold(N_FOLDS, shuffle=True, random_state=rep)
        yield from sk.split(idx, y)
    elif protocol == "bursts":
        sk = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=rep)
        yield from sk.split(idx, y, g)
    elif protocol == "blocks":
        for k in range(N_BLOCKS):
            yield idx[b != k], idx[b == k]
    else:
        raise ValueError(protocol)


# ----------------------------------------------------------------- metrics
def metrics(y, p):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
        "recall": {c: float(r) for c, r in zip(CLASSES, recall_score(y, p, labels=[0, 1, 2], average=None, zero_division=0))},
        "confusion": confusion_matrix(y, p, labels=[0, 1, 2]).tolist(),
    }


def bootstrap_ci(y, p, g, n=2000, seed=0):
    """95 % CI of the accuracy, resampling the bursts (not the images)."""
    rng = np.random.default_rng(seed)
    ids = np.unique(g)
    by_group = {gg: np.where(g == gg)[0] for gg in ids}
    accs = []
    for _ in range(n):
        draw = rng.choice(ids, len(ids), replace=True)
        ii = np.concatenate([by_group[gg] for gg in draw])
        accs.append((y[ii] == p[ii]).mean())
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]


def split_leak(train, test, g, t):
    """How many test images have a "twin" of the same burst in the training set."""
    g_train = set(g[train])
    twins = int(sum(g[i] in g_train for i in test))
    gap = [float(np.min(np.abs(t[train] - t[i]))) for i in test]
    return {"test_with_twin_in_train": twins, "n_test": int(len(test)),
            "median_gap_s_to_train": float(np.median(gap))}


# ----------------------------------------------------------------- quick probe
def features(X, norm):
    import tensorflow as tf

    base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False,
                                             weights="imagenet", pooling="avg")
    x = X.astype(np.float32)
    x = x / 255.0 if norm == "notebook" else x / 127.5 - 1.0
    return base.predict(x, batch_size=32, verbose=0)


def quick(n_rep):
    X, y, t, names = load()
    g = bursts(t)
    b = blocks(t, g)
    out = {"description": "Linear probe (logistic regression) on frozen MobileNetV2 features, no augmentation",
           "n_images": int(len(y)), "n_bursts": int(len(np.unique(g))), "burst_gap_s": BURST_GAP,
           "classes_per_block": {int(k): np.bincount(y[b == k], minlength=3).tolist() for k in range(N_BLOCKS)},
           "results": {}}
    for norm in ("notebook", "standard"):       # inputs in [0, 1] as in the notebook, or in [-1, 1] as MobileNetV2 expects
        f_cache = CACHE / f"features_{norm}.npy"
        if f_cache.exists():
            F = np.load(f_cache)
        else:
            t0 = time.time()
            F = features(X, norm)
            np.save(f_cache, F)
            print(f"features {norm}: {time.time() - t0:.0f} s")
        clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))

        # original split
        tr, va, te = notebook_split(len(y))
        m = clf().fit(F[np.r_[tr, va]], y[np.r_[tr, va]])
        r0 = metrics(y[te], m.predict(F[te]))
        r0["leak"] = split_leak(np.r_[tr, va], te, g, t)
        out["results"][f"{norm}/split_notebook"] = r0

        for proto in ("random", "bursts", "blocks"):
            reps = 1 if proto == "blocks" else n_rep
            accs, f1s, conf = [], [], np.zeros((3, 3), int)
            first = None
            for rep in range(reps):
                p = np.full(len(y), -1)
                for tr, te in splits(proto, y, g, b, rep):
                    p[te] = clf().fit(F[tr], y[tr]).predict(F[te])
                mm = metrics(y, p)
                accs.append(mm["accuracy"])
                f1s.append(mm["macro_f1"])
                conf += np.array(mm["confusion"])
                if first is None:
                    first = (p.copy(), mm)
            out["results"][f"{norm}/{proto}"] = {
                "repetitions": reps,
                "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
                "macro_f1_mean": float(np.mean(f1s)),
                "ci95_accuracy_rep0": bootstrap_ci(y, first[0], g),
                "recall_rep0": first[1]["recall"],
                "confusion_sum": conf.tolist(),
            }
            print(f"{norm:9s} {proto:10s} acc {np.mean(accs):.3f} +- {np.std(accs):.3f}  F1 {np.mean(f1s):.3f}")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "step1_linear_probe.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------- notebook recipe
def train_recipe(Xtr, ytr, Xva, yva, seed):
    """Reproduces the cells of the 2025 notebook (MobileNetV2 ImageNet)."""
    import tensorflow as tf
    from tensorflow.keras import layers
    from tensorflow.keras.callbacks import EarlyStopping

    tf.keras.utils.set_random_seed(seed)
    aug = tf.keras.Sequential([layers.RandomFlip("horizontal"),
                               layers.RandomRotation(0.05),
                               layers.RandomZoom(0.05)])

    def ds(X, y, train):
        d = tf.data.Dataset.from_tensor_slices((X.astype(np.float32) / 255.0, y.astype(np.int32)))
        if train:
            d = d.shuffle(len(X), seed=seed).map(lambda a, c: (aug(a), c), num_parallel_calls=tf.data.AUTOTUNE)
        return d.batch(32).prefetch(tf.data.AUTOTUNE)

    dtr, dva = ds(Xtr, ytr, True), ds(Xva, yva, False)
    base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inp = tf.keras.Input(shape=(IMG, IMG, 3))
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    model = tf.keras.Model(inp, layers.Dense(3, activation="softmax")(x))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(dtr, validation_data=dva, epochs=300, verbose=0,
                   callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)])
    base.trainable = True
    for layer in base.layers[:100]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(5e-6), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(dtr, validation_data=dva, epochs=300, verbose=0,
                   callbacks=[EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True)])
    return model, len(h1.history["loss"]), len(h2.history["loss"])


def predict(model, X):
    return np.argmax(model.predict(X.astype(np.float32) / 255.0, batch_size=32, verbose=0), axis=1)


def full():
    X, y, t, names = load()
    g = bursts(t)
    b = blocks(t, g)
    RES.mkdir(parents=True, exist_ok=True)
    f_out = RES / "step1_notebook_recipe.json"
    out = json.loads(f_out.read_text(encoding="utf-8")) if f_out.exists() else {"results": {}}

    def save():
        f_out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1) original split, three training seeds
    if "split_notebook" not in out["results"]:
        tr, va, te = notebook_split(len(y))
        runs = []
        for s in (0, 1, 2):
            t0 = time.time()
            m, e1, e2 = train_recipe(X[tr], y[tr], X[va], y[va], s)
            r = metrics(y[te], predict(m, X[te]))
            r.update({"seed": s, "epochs_head": e1, "epochs_ft": e2, "duration_s": round(time.time() - t0)})
            runs.append(r)
            print(f"split_notebook seed {s}: acc {r['accuracy']:.3f}  ({r['duration_s']} s)", flush=True)
        out["results"]["split_notebook"] = {"runs": runs, "leak": split_leak(np.r_[tr, va], te, g, t)}
        save()

    # 2) cross-validation, one repetition per protocol
    for proto in ("random", "bursts", "blocks"):
        if proto in out["results"]:
            continue
        p = np.full(len(y), -1)
        details = []
        for k, (tr, te) in enumerate(splits(proto, y, g, b, 0)):
            # inner validation for early stopping, of the same kind as the protocol
            if proto == "random":
                sv = StratifiedKFold(10, shuffle=True, random_state=k)
                itr, iva = next(sv.split(tr, y[tr]))
            else:
                sv = GroupShuffleSplit(1, test_size=0.1, random_state=k)
                itr, iva = next(sv.split(tr, y[tr], g[tr]))
            t0 = time.time()
            m, e1, e2 = train_recipe(X[tr[itr]], y[tr[itr]], X[tr[iva]], y[tr[iva]], k)
            p[te] = predict(m, X[te])
            acc_k = float((p[te] == y[te]).mean())
            details.append({"fold": k, "n_test": int(len(te)), "accuracy": acc_k,
                            "epochs_head": e1, "epochs_ft": e2, "duration_s": round(time.time() - t0)})
            print(f"{proto} fold {k}: acc {acc_k:.3f}  ({details[-1]['duration_s']} s)", flush=True)
        r = metrics(y, p)
        r["ci95_accuracy"] = bootstrap_ci(y, p, g)
        r["folds"] = details
        r["errors"] = [f"{names[i]} -> {CLASSES[p[i]]}" for i in np.where(p != y)[0]]
        out["results"][proto] = r
        save()
        print(f"== {proto}: acc {r['accuracy']:.3f} CI95 {r['ci95_accuracy']}  F1 {r['macro_f1']:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "quick", "full"])
    ap.add_argument("--rep", type=int, default=20, help="repetitions (quick mode)")
    a = ap.parse_args()
    {"prep": prepare, "quick": lambda: quick(a.rep), "full": full}[a.mode]()
