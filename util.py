import os
from utils.utils_data import *
from utils.utils_model import *


def check_dir(loc):
    if not os.path.exists(loc):
        os.makedirs(loc)
