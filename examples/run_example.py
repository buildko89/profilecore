import pandas as pd
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from profilecore.core.config import ProfileCoreConfig
from profilecore.pipeline.runner import ProfileCorePipeline


def main():
    df = pd.read_csv("examples/survey_sample.csv")
    config = ProfileCoreConfig.from_json("examples/profilecore_config.json")
    pipeline = ProfileCorePipeline(config=config)
    pipeline.run_survey_analysis(
        df=df,
        text_col="text",
        q1_target="satisfaction",
        q1_features=["gender", "age_group"],
        q2_target="will_recommend",
        q2_features=["gender", "age_group"],
    )


if __name__ == "__main__":
    main()
