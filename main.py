from pyspark.sql import SparkSession
from pyspark.sql.functions import col, explode, split, collect_set
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.clustering import KMeans
from pyspark.ml import Pipeline
import matplotlib.pyplot as plt

# -----------------------------
# Initialize Spark
# -----------------------------
spark = SparkSession.builder.appName("CareerRetirementPlanner").getOrCreate()

# -----------------------------
# Load CSVs
# -----------------------------
professions_df = spark.read.option("header", True).csv("data/professions_skills.csv")
interests_df = spark.read.option("header", True).csv("data/interests_career.csv")
retirement_df = spark.read.option("header", True).csv("data/retirement_plan.csv")
investments_df = spark.read.option("header", True).csv("data/investments.csv")

# -----------------------------
# Preprocess for ML Module
# -----------------------------
# Explode skills for clustering
interests_exploded = interests_df.withColumn("career", explode(split(col("recommended_careers"), ";")))\
                                 .withColumn("skill", explode(split(col("suggested_skills"), ";")))

# StringIndexer + OneHotEncoder
skill_indexer = StringIndexer(inputCol="skill", outputCol="skill_index")
skill_encoder = OneHotEncoder(inputCols=["skill_index"], outputCols=["skill_vec"])

# VectorAssembler (ML requires a feature vector)
assembler = VectorAssembler(inputCols=["skill_vec"], outputCol="features")

# KMeans Clustering
kmeans = KMeans(featuresCol="features", predictionCol="cluster", k=10, seed=42)

# Pipeline
pipeline = Pipeline(stages=[skill_indexer, skill_encoder, assembler, kmeans])

# Fit the model
ml_model = pipeline.fit(interests_exploded)
clustered_df = ml_model.transform(interests_exploded)
ml_model.write().overwrite().save("models/career_kmeans_model")  # Save model

# -----------------------------
# Module: Career Planning
# -----------------------------
def career_plan():
    print("\n--- Career Planning ---")
    interest = input("Enter your interest (AI, Sports, Finance, Art, Coding): ").title()
    matched = interests_exploded.filter(col("interest").contains(interest))
    
    if matched.count() == 0:
        print("No careers found for this interest.")
        return

    careers_skills = matched.groupBy("career").agg(collect_set("skill").alias("skills"))
    print("\nRecommended Careers and Skills:")
    for row in careers_skills.collect():
        print(f"- Career: {row['career']}")
        print(f"  Skills: {', '.join(row['skills'])}\n")

    careers_skills.write.mode("overwrite").parquet("output/career_recommendations.parquet")
    print("Career recommendations saved to 'output/career_recommendations.parquet'")

# -----------------------------
# Module: Upskilling
# -----------------------------
def upskilling_plan():
    print("\n--- Upskilling Plan ---")
    profession = input("Enter your current profession: ").title()
    matched = professions_df.filter(col("profession").contains(profession))
    
    if matched.count() == 0:
        print("No profession found.")
        return
    
    print("\nRecommended Skills and Resources:")
    for row in matched.collect():
        skills = row['skills'].split(";")
        resources = row['recommended_resources'].split(";")
        print(f"- Skills: {', '.join(skills)}")
        print(f"  Resources: {', '.join(resources)}\n")
    
    matched.write.mode("overwrite").parquet("output/upskilling_plan.parquet")
    print("Upskilling plan saved to 'output/upskilling_plan.parquet'")

# -----------------------------
# Module: Retirement Planning
# -----------------------------
def retirement_plan():
    print("\n--- Retirement Planning ---")
    try:
        age = int(input("Enter your current age: "))
        monthly_income = float(input("Enter your monthly income: "))
        monthly_expenses = float(input("Enter your monthly expenses: "))
        retirement_age = int(input("Enter your planned retirement age: "))
    except ValueError:
        print("Invalid input. Please enter numeric values.")
        return

    years_to_retirement = retirement_age - age
    if years_to_retirement <= 0:
        print("Retirement age must be greater than current age.")
        return

    annual_savings = (monthly_income - monthly_expenses) * 12
    inflation_rate = 0.06
    expected_return_rate = 0.08
    retirement_corpus = annual_savings * (((1 + expected_return_rate)**years_to_retirement - (1 + inflation_rate)**years_to_retirement) / (expected_return_rate - inflation_rate))
    
    print(f"\nEstimated Retirement Corpus at age {retirement_age}: {round(retirement_corpus,2)}")
    
    # Top 5 investment suggestions
    sorted_investments = investments_df.orderBy(col("expected_return").desc())
    print("\nTop Investment Options:")
    for row in sorted_investments.take(5):
        print(f"- {row['investment_type']} (Risk: {row['risk_level']}, Return: {row['expected_return']}%, Liquidity: {row['liquidity']})")

    corpus_df = spark.createDataFrame([(age, retirement_age, retirement_corpus)], ["current_age", "retirement_age", "estimated_corpus"])
    corpus_df.write.mode("overwrite").parquet("output/retirement_corpus.parquet")
    print("Retirement corpus saved to 'output/retirement_corpus.parquet'")

    # Optional visualization
    try:
        years = list(range(age, retirement_age+1))
        corpus_growth = [annual_savings * (((1 + expected_return_rate)**(y-age) - (1 + inflation_rate)**(y-age)) / (expected_return_rate - inflation_rate)) for y in years]
        plt.plot(years, corpus_growth, marker='o')
        plt.xlabel("Age")
        plt.ylabel("Estimated Corpus")
        plt.title("Retirement Corpus Growth Over Time")
        plt.grid(True)
        plt.show()
    except:
        pass

# -----------------------------
# Module: ML-Based Career Recommendation
# -----------------------------
# -----------------------------
# ML-Based Career Recommendation
def ml_career_recommendation():
    print("\n--- ML-Based Career Recommendation ---")
    user_input = input("Enter 2-3 skills you have (semicolon-separated): ")
    skills = [s.strip().lower() for s in user_input.split(";")]

    user_df = spark.createDataFrame([(s,) for s in skills], ["skill"])

    try:
        transformed = model_pipeline.transform(user_df)
        user_cluster = transformed.select("cluster").collect()[0][0]

        # recommendation logic
        recommended_careers = career_mapping.get(user_cluster, ["No careers found for this cluster"])
        print(f"Recommended careers based on your skills: {recommended_careers}")

    except Exception as e:
        # If the StringIndexer fails due to unseen labels, show this message
        print("No skills trained for this yet. Please try different skills.")


# -----------------------------
# Main Menu
# -----------------------------
def main():
    print("\nWelcome to Career, Upskilling & Retirement Planner")
    print("Select an option:")
    print("1. Career Planning (Students/ Beginners)")
    print("2. Upskilling Plan (Professionals)")
    print("3. Retirement Planning")
    print("4. ML-Based Career Recommendation")
    
    choice = input("Enter 1, 2, 3, or 4: ").strip()
    
    if choice == "1":
        career_plan()
    elif choice == "2":
        upskilling_plan()
    elif choice == "3":
        retirement_plan()
    elif choice == "4":
        ml_career_recommendation()
    else:
        print("Invalid choice. Please select 1, 2, 3, or 4.")

if __name__ == "__main__":
    main()
