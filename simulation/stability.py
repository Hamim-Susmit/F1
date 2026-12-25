"""Optional reruns to separate random simulation noise from race uncertainty."""

import pandas as pd

from simulation.replay import OUT, archive, entries, race_scores, replay


def main():
    results = archive()
    data = entries(results)
    summaries = []
    for seed in [42, 43, 44]:
        sim = pd.concat(replay(data, results, seed), ignore_index=True)
        sim = sim.merge(
            data[["date", "driver", "finish"]],
            on=["date", "driver"],
            how="left",
            validate="m:1",
        )
        if seed == 42:
            pd.testing.assert_frame_equal(
                pd.read_csv(OUT / "predictions.csv"), sim, atol=0.00000051, rtol=0
            )
        scores = (
            race_scores(sim).groupby("model")[["mae", "brier"]].mean().reset_index()
        )
        print(seed, scores, flush=True)
        summaries.append(scores.assign(seed=seed))
    pd.concat(summaries).to_csv(OUT / "stability.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
