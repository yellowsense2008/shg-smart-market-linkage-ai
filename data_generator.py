import pandas as pd
import numpy as np
import random

np.random.seed(42)

# Number of synthetic records
NUM_RECORDS = 5000

districts = ["Vijayawada", "Guntur", "Visakhapatnam", "Tirupati", "Kurnool"]
product_categories = ["Food Processing", "Handicrafts", "Textiles", "Local Services"]
buyer_types = ["Retail_Buyer", "Govt_Procurement", "ECommerce_Platform", "Wholesale_Distributor"]

data = []

for i in range(NUM_RECORDS):
    district = random.choice(districts)
    category = random.choice(product_categories)

    unit_price = round(np.random.uniform(50, 1000), 2)
    production_capacity = np.random.randint(50, 500)
    inventory_status = np.random.randint(10, 300)
    revenue = round(np.random.uniform(10000, 200000), 2)
    feedback_score = round(np.random.uniform(2.5, 5.0), 2)
    delivery_rate = round(np.random.uniform(0.6, 1.0), 2)
    repeat_rate = round(np.random.uniform(0.3, 0.9), 2)

    # Logical buyer assignment rules
    if production_capacity > 350 and delivery_rate > 0.85:
        buyer = "Wholesale_Distributor"
    elif unit_price < 200 and category == "Food Processing":
        buyer = "Govt_Procurement"
    elif feedback_score > 4.3:
        buyer = "ECommerce_Platform"
    else:
        buyer = "Retail_Buyer"
        
   # Introduce controlled randomness (10% noise)
    if random.random() < 0.1:
        buyer = random.choice(buyer_types)

    data.append([
        district,
        category,
        unit_price,
        production_capacity,
        inventory_status,
        revenue,
        feedback_score,
        delivery_rate,
        repeat_rate,
        buyer
    ])

columns = [
    "district",
    "product_category",
    "unit_price",
    "monthly_production_capacity",
    "inventory_status",
    "historical_monthly_revenue",
    "avg_customer_feedback_score",
    "on_time_delivery_rate",
    "repeat_buyer_rate",
    "recommended_buyer_type"
]

df = pd.DataFrame(data, columns=columns)

df.to_csv("synthetic_shg_data.csv", index=False)

print("Synthetic dataset generated successfully!")