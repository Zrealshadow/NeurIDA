

from typing import Optional
import pandas as pd
from relbench.base import Database, Table, Dataset
from relbench.datasets.hm import HMDataset as RDBenchHMDataset
import os

class HMDataset(RDBenchHMDataset):
    name = "hm"

    def make_dbm(self) -> Database:
        db = super().make_db()
        return db
    
    def get_db(self, upto_test_timestamp=True):
        pass