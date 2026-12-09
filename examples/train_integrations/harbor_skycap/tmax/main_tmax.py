"""The Tmax recipe's entrypoint: ``main_harbor_skycap`` with Tmax's capped DPPO loss registered first.

    DPPO_RATIO_CAP=10 uv run ... -m examples.train_integrations.harbor_skycap.tmax.main_tmax \\
        trainer.algorithm.policy_loss_type=dppo_capped ...

``DPPO_RATIO_CAP`` (default 10, Tmax's) is read here, in the driver, and baked into the registered loss, which
SkyRL ships to the training workers. ``run_tmax.sh`` sets both.
"""

import os

from examples.train_integrations.harbor_skycap.entrypoints.main_harbor_skycap import main as harbor_skycap_main
from examples.train_integrations.harbor_skycap.tmax.dppo_capped import register_dppo_capped


def main() -> None:
    register_dppo_capped(float(os.environ.get("DPPO_RATIO_CAP", "10")))
    harbor_skycap_main()


if __name__ == "__main__":
    main()
