from data.privalert import PrivAlert
from data.vispr import VISPR

from torch.utils.data import DataLoader
from helpers import collate_fn


def init_data(name, path, shuffle=False, batch_size=1):
    if name.lower() == "vispr":
        return DataLoader(
            VISPR(path), batch_size=1, shuffle=shuffle, collate_fn=collate_fn
        )
    elif name.lower() == "privalert":
        return DataLoader(
            PrivAlert(path), batch_size=1, shuffle=shuffle, collate_fn=collate_fn
        )
    else:
        raise Exception(f"Dataset {name} is not available")

if __name__=="__main__":
    path = "/home/work/data/privacy/dataset/PrivBench-Family/PrivBench"
    dataset = init_data("vispr", path)
    print(len(dataset))