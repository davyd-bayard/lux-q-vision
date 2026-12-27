Held-out games, each predicted once with the weights of 24 December (3 seeds per model).

- p10 (24 December): `holdout.json`, `meta_public.json`, `proba_<model>.npy`.
- p11 and p12 (27 December, Amendment 3 of `docs/PROTOCOL.md`): `meta_public_p11.json`, `meta_public_p12.json`,
  `proba_<model>_p11.npy`, `proba_<model>_p12.npy`.
- `three_games.json`: report for p11 + p12, p10 + p11 + p12 and each game, made by `bench/holdout_three_games.py`.

Each `proba` array has shape (3 seeds, frames, 3 classes HIT / IDLE / MISS), in the order of the matching meta file.
