from pathlib import Path

import pandas as pd

from mobgap.data.validation_results import ValidationResultLoader


def test_load_single_results_sustain_weartime_local(tmp_path: Path) -> None:
    result_dir = tmp_path / "weartime_loso_no_exc_min8h" / "sustain_weartime" / "WtdMegaritisSignal__default"
    result_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "fold": 0,
                "recording_type": "human_movement",
                "participant_id": "001",
                "recording_id": "human_movement_001_rec",
                "recording_day": "2025-11-25",
                "accuracy": 0.98,
            }
        ]
    ).to_csv(result_dir / "single_results.csv", index=False)

    loader = ValidationResultLoader("weartime_loso_no_exc_min8h", result_path=tmp_path)
    df = loader.load_single_results("WtdMegaritisSignal__default", "sustain_weartime")

    assert list(df.index.names) == [
        "fold",
        "recording_type",
        "participant_id",
        "recording_id",
        "recording_day",
    ]
    assert df["accuracy"].tolist() == [0.98]
