from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor



def get_models():
    models = {
        "elastic": ElasticNet(alpha=0.001, l1_ratio=0.5),
        "rf": RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            random_state=42
        ),
        "gbr": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
    }
    return models
