from loader.config_loader import ConfigLoader
from services.vector_store_manager_initialiser import VectorStoreManagerInitialiser


def main():
    configuration = ConfigLoader.load("config.json")

    manager = VectorStoreManagerInitialiser.create(configuration)
    manager.load()


if __name__ == "__main__":
    main()