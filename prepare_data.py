"""Clean Lending Club data: finished 36-month loans issued 2012-2015, no leaky columns."""
import pandas as pd

USE_COLS = [
    "loan_amnt", "term", "emp_length", "home_ownership", "annual_inc",
    "verification_status", "issue_d", "loan_status", "purpose", "addr_state",
    "dti", "delinq_2yrs", "fico_range_low", "fico_range_high", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc",
]

df = pd.read_csv("data/accepted_2007_to_2018Q4.csv.gz",
                 usecols=USE_COLS, low_memory=False)

# keep only loans with a known final outcome
df = df[df.loan_status.isin(["Fully Paid", "Charged Off"])].copy()
df["default"] = (df.loan_status == "Charged Off").astype(int)

# 36-month loans issued 2012-2015 (older loans have finished their term)
df["issue_d"] = pd.to_datetime(df.issue_d, format="%b-%Y")
df = df[df.term.str.strip() == "36 months"]
df = df[(df.issue_d >= "2012-01-01") & (df.issue_d <= "2015-12-31")]

df["emp_length"] = (df.emp_length.fillna("0")
                      .str.replace("< 1 year", "0")
                      .str.extract(r"(\d+)")[0].astype(float))
df["fico"] = (df.fico_range_low + df.fico_range_high) / 2

df = df.drop(columns=["term", "loan_status", "fico_range_low", "fico_range_high"])
df.to_parquet("data/loans_clean.parquet", index=False)

ref = df[df.issue_d < "2014-01-01"]
print("rows:", len(df), "| reference (2012-13):", len(ref),
      "| stream (2014-15):", len(df) - len(ref),
      "| default rate:", round(df.default.mean(), 3))
