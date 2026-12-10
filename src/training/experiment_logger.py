"""Optional W&B adapter; importing/training offline never imports wandb."""
import logging

class ExperimentLogger:
    def __init__(self, config):
        self.config = config
        self.settings = config.get("wandb", {})
        self.enabled = bool(self.settings.get("enabled", False))
        self.run = None
        self._wandb = None

    def start(self, mode="train"):
        if not self.enabled or self.run is not None:
            return
        try:
            import wandb
            self._wandb = wandb
            project = self.settings.get("project", "cellinsight")
            self.run = wandb.init(project=project if mode == "train" else project + "-inference",
                name=self.settings.get("name"), tags=self.settings.get("tags", []),
                entity=self.settings.get("entity"), config=self.config,
                mode=self.settings.get("mode", "online"), reinit=True)
        except Exception:
            logging.getLogger(__name__).exception("W&B unavailable; continuing with local training logs")
            self.enabled = False

    def log(self, values, **kwargs):
        if self.run is not None:
            self.run.log(values, **kwargs)

    def image(self, array, **kwargs):
        return self._wandb.Image(array, **kwargs) if self.run is not None else None

    def finish(self):
        if self.run is not None:
            try:
                self.run.finish()
            finally:
                self.run = None
