"""The MLflow pyfunc model, logged from code: MLflow copies this file into the model folder and runs it
on load, so the registry holds no pickled wrapper. predict returns the score of each lead row."""
import pandas as pd
from mlflow.models import set_model
from mlflow.pyfunc import PythonModel


class ScorerModel(PythonModel):
    def load_context(self, context):
        from leadflow.scorer import load_scorer

        self.scorer = load_scorer(context.artifacts["scorer"])

    def predict(self, context, model_input, params=None):
        return self.scorer.score_frame(pd.DataFrame(model_input))[["score"]]


set_model(ScorerModel())
