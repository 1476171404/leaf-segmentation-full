from .CVPPPDataset import CVPPPDataset
from .MSUDataset import MSUDataset


def get_dataset(name, dataset_opts):
    datasets = {"cvppp": CVPPPDataset, "msu": MSUDataset}
    return datasets[name](**dataset_opts)
