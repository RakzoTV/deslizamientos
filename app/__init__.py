from flask import Flask
from flask_cors import CORS


def create_app():
    app = Flask(__name__)
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    from .routes.preprocess import bp_preprocess
    from .routes.train import bp_train
    from .routes.predict import bp_predict
    from .routes.heatmap import bp_heatmap

    app.register_blueprint(bp_preprocess)
    app.register_blueprint(bp_train)
    app.register_blueprint(bp_predict)
    app.register_blueprint(bp_heatmap)

    return app
