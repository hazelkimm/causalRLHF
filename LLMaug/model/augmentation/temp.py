import pandas as pd

ds = pd.read_csv("augmented_data_all.csv")
print("content fixed all:", len(ds))

ds1 = pd.read_csv("augmented_data_target_bin.csv")
print("content fixed target:", len(ds1))


ds2 = pd.read_csv("augmented_data_all_length_fixed.csv")
print("length fixed all:", len(ds2))


ds3 = pd.read_csv("augmented_data_target_bin_length_fixed.csv")
print("length fixed target:", len(ds3))