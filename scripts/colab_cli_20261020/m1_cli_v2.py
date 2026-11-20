"""New single-alias controller; old CLI and old M1 attempt stay unchanged."""
from scripts.colab_cli_20261020.m1_control_v2 import configure
configure()
from scripts.colab_cli_20261020.m1_cli import main
if __name__ == '__main__':
    main()
