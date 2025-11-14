import os

# Forcer PySpark à utiliser Java 17
os.environ["JAVA_HOME"] = "/usr/local/opt/openjdk@17"
os.environ["PATH"] = os.environ["JAVA_HOME"] + "/bin:" + os.environ["PATH"]

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import matplotlib.pyplot as plt
import seaborn as sns



spark = SparkSession.builder \
    .appName("FinanceStats") \
    .getOrCreate()

df = spark.read.csv(
    "/Users/esteban/DataProject/data_exercises/formation_data/1_pandas_numpy/datasets/flights.csv",
    header=True,
    inferSchema=True
)

df.show(5)
df.printSchema()

#exerice 1 : Pour les colonnes numériques (Distance, AirTime, DepDelay, ArrDelay si présentes) :
#Calculer moyenne, min, max.
#Calculer écart-type et variance.

num_df = df.select("distance","air_time", "dep_delay", "dep_time","arr_time")

distance_mean = num_df.agg(F.mean(F.col("distance")).alias("distance_mean"))
air_time_min = num_df.agg(F.min(F.col("air_time")).alias("air_time_min"))
DepDelay_max = num_df.agg(F.max(F.col("dep_delay")).alias("dep_delay_max"))
distance_mean.show()
air_time_min.show()
DepDelay_max.show()


distance_et = num_df.agg(F.variance(F.col("distance")).alias("distance_var")).show()
air_time_et = num_df.agg(F.variance(F.col("air_time")).alias("air_time_var")).show()
DepDelay_et = num_df.agg(F.variance(F.col("dep_delay")).alias("dep_delay_var")).show()


distance_var = num_df.agg(F.stddev(F.col("distance")).alias("distance_stddev")).show()
air_time_var = num_df.agg(F.stddev(F.col("air_time")).alias("air_time_stddev")).show()
DepDelay_var = num_df.agg(F.stddev(F.col("dep_delay")).alias("dep_delay_stddev")).show()


distance_median = num_df.agg(F.median(F.col("distance")).alias("distance_median")).show()
air_time_median = num_df.agg(F.median(F.col("air_time")).alias("air_time_median")).show()
DepDelay_median = num_df.agg(F.median(F.col("dep_delay")).alias("dep_delay_median")).show()

q1_distance = df.stat.approxQuantile("distance", [0.75], 0.01)
print("Q3 Distance:", q1_distance[0])


#Exercice 2 : GROUPBY

carrier_df = df.groupBy(F.col("name")).agg(F.mean(F.col("arr_delay"))).show()
month_df = df.groupBy(F.col("month")).agg(F.stddev(F.col("distance"))).show()



# Créer le DataFrame final avec toutes les statistiques pour AirTime et Distance
final_df = df.agg(
    # AirTime
    F.mean("air_time").alias("Mean_AirTime"),
    F.expr("percentile_approx(air_time, 0.5)").alias("Median_AirTime"),
    F.variance("air_time").alias("Var_AirTime"),
    F.stddev("air_time").alias("StdDev_AirTime"),
    F.min("air_time").alias("Min_AirTime"),
    F.max("air_time").alias("Max_AirTime"),
    
    # Distance
    F.mean("distance").alias("Mean_Distance"),
    F.expr("percentile_approx(distance, 0.5)").alias("Median_Distance"),
    F.variance("distance").alias("Var_Distance"),
    F.stddev("distance").alias("StdDev_Distance"),
    F.min("distance").alias("Min_Distance"),
    F.max("distance").alias("Max_Distance")
)

# Afficher le DataFrame final
final_df.show()

# Exporter en CSV
final_df.coalesce(1).write.mode("overwrite").csv("summary_airlines.csv", header=True)

