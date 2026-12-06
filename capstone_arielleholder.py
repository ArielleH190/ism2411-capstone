"""
ISM2411 Capstone — Accounting Dataset Analysis
Author: Arielle Holder
Date:   12/6/26

Business Questions:
1. Which Expense Category drove the highest total spending, and was that consistent across all departments?
2. What is the monthly trend in invoice expenditures, and which months exceeded the annual monthly average?
3. What share of total expenditures comes from the top 10% of invoices?

AI Disclosure: Used AI for simple assistance with syntax lookup and debugging standard pandas/matplotlib functions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_accounting.csv"   # ← your dataset's file
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: cannot attribute expenditures without an invoice number and amount
df = df.dropna(subset=["invoice_number", "amount"])

# Parse invoice_date — coerce bad dates to NaT
df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")

# Fix amount: strip "$" and ",", convert to float
df["amount"] = df["amount"].astype(str).str.replace("$", "", regex=False)
df["amount"] = df["amount"].str.replace(",", "", regex=False).str.strip()
df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

# Exclude negative amounts (erroneous entries)
# Reason: core analysis focuses on positive corporate expenditure totals
df = df[df["amount"] >= 0]

# Remove impossible values that describe() reveals by filtering them out cleanly
# Reason: a days_to_pay value greater than 365 is a placeholder entry, not a real payment cycle
df = df[(df["days_to_pay"].isna()) | (df["days_to_pay"] <= 365)]

# Fill missing department with 'Unassigned' (low impact on aggregate totals)
df["department"] = df["department"].fillna("Unassigned")

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
df["expense_category"] = df["expense_category"].str.strip().str.lower()
df["expense_category"] = df["expense_category"].replace(
    {"sofware": "software", "office suplies": "office supplies"}
).str.title()

# Reset index and remove duplicates
df = df.reset_index(drop=True).drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Drop rows with unparseable or missing invoice dates so .dt accessor works smoothly
df = df.dropna(subset=["invoice_date"])
df["month"] = df["invoice_date"].dt.to_period("M").astype(str)
df["quarter"] = df["invoice_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe(include="all"))
print("\nTotal Amount by Expense Category:")
print(df.groupby("expense_category")["amount"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which Expense Category drove the highest total spending, and was that consistent across all departments?
# Divide by 1,000,000 so the chart displays in millions instead of 1e6
cat_dept = df.groupby(["expense_category", "department"])["amount"].sum().unstack(fill_value=0) / 1e6
category_totals = df.groupby("expense_category")["amount"].sum().sort_values(ascending=False)
top_cat = category_totals.index[0]
top_amt = category_totals.iloc[0]
total_spend = df["amount"].sum()
print(f"[Finding] {top_cat} drove ${top_amt:,.2f}, representing {(top_amt/total_spend)*100:.1f}% of total spend.")

plt.figure(figsize=(10, 6))
cat_dept.plot(kind="bar", stacked=True, figsize=(10, 6), colormap="tab10")
plt.title("Total Spending by Expense Category across Departments")
plt.xlabel("Expense Category")
plt.ylabel("Total Amount ($ in Millions)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Department", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig("charts/spending_by_category_and_dept.png")
plt.close()
# Interpretation: Consulting and Software drive the highest total spending, with Information Technology and Finance bearing the largest shares of those expenditures.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# What is the monthly trend in invoice expenditures, and which months exceeded the annual monthly average?
# Divide by 1,000,000 so the chart displays in millions instead of 1e6
monthly_spend = df.groupby("month")["amount"].sum().reset_index()
monthly_spend["amount"] = monthly_spend["amount"] / 1e6
annual_avg = monthly_spend["amount"].mean()
print(f"[Finding] Average monthly expenditure across the year is ${annual_avg:,.2f} million.")

plt.figure(figsize=(12, 5))
sns.lineplot(data=monthly_spend, x="month", y="amount", marker="o", color="b", linewidth=2)
plt.axhline(annual_avg, color="r", linestyle="--", label=f"Annual Monthly Avg (${annual_avg:,.2f}M)")
plt.title("Monthly Expenditure Trend Over Time")
plt.xlabel("Month")
plt.ylabel("Total Amount ($ in Millions)")
plt.xticks(rotation=90)
plt.legend()
plt.tight_layout()
plt.savefig("charts/monthly_expenditure_trend.png")
plt.close()
# Interpretation: Monthly expenditures remain below the $1.65M annual average from February through November (dipping to a low of roughly $1.25M in July), but spike sharply above it during January (~$2.85M) and December (~$2.40M).

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# What share of total expenditures comes from the top 10% of invoices (top-tier concentration)?
p90 = np.percentile(df["amount"], 90)
top_tier = df[df["amount"] >= p90]
top_tier_sum = top_tier["amount"].sum()
top_tier_pct = (top_tier_sum / total_spend) * 100
print(f"[Finding] Invoices above the 90th percentile (${p90:,.2f}) accounted for ${top_tier_sum:,.2f}, or {top_tier_pct:.1f}% of total spending.")

plt.figure(figsize=(8, 5))
sns.histplot(df["amount"], bins=50, kde=True, color="purple")
plt.axvline(p90, color="red", linestyle="--", label=f"90th Percentile (${p90:,.2f})")
plt.title("Distribution of Invoice Amounts and Top-Tier Concentration")
plt.xlabel("Invoice Amount ($)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig("charts/top_tier_concentration.png")
plt.close()
# Interpretation: The distribution of invoice amounts is heavily right-skewed, with the vast majority of invoices clustered at lower values and the 90th percentile standing at $12,709.02.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df_export = df.rename(columns={
    "invoice_number": "Invoice Number",
    "invoice_date": "Invoice Date",
    "vendor": "Vendor",
    "expense_category": "Expense Category",
    "department": "Department",
    "amount": "Amount",
    "payment_terms": "Payment Terms",
    "days_to_pay": "Days To Pay",
    "month": "Month",
    "quarter": "Quarter"
})

df.to_csv("data/clean_accounting_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_accounting_data.csv")