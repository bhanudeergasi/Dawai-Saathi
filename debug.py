import pandas as pd

print("🔍 Scanning raw CSV data for 'centella'...")
df = pd.read_csv('medicines_clean.csv')

# Search for just one word to guarantee we catch it, regardless of typos in the second word
results = df[df['Generic Name'].str.contains('centella', case=False, na=False)]

if results.empty:
    print("❌ CRITICAL ERROR: The word 'centella' does not exist anywhere in the Generic Name column!")
else:
    print(f"✅ Found {len(results)} matches! Here is the EXACT raw text in the database:")
    for index, row in results.iterrows():
        print(f"Row {index}:")
        print(f"  Brand Name:   '{row['Brand Name']}'")
        print(f"  Generic Name: '{row['Generic Name']}'")
        print("-" * 40)