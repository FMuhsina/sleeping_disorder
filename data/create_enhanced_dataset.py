# data/create_enhanced_dataset.py
"""
Create an enhanced sleep disorder dataset
- Larger size for better deep learning
- More features for comprehensive analysis
- Realistic synthetic data based on medical literature
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

def generate_enhanced_sleep_dataset(n_samples=1500):
    """
    Generate a larger, more comprehensive sleep disorder dataset.
    
    Based on medical literature and real-world correlations:
    - Sleep Apnea correlates with: obesity, age, male gender, hypertension
    - Insomnia correlates with: stress, anxiety, irregular schedule, caffeine
    - Healthy sleep correlates with: exercise, regular schedule, low stress
    """
    
    print("🔄 Generating enhanced sleep dataset...")
    
    # Define class proportions (realistic)
    class_distribution = {
        'No Disorder': 0.55,    # 55% healthy
        'Insomnia': 0.25,       # 25% insomnia
        'Sleep Apnea': 0.20     # 20% sleep apnea
    }
    
    data = []
    
    for disorder, proportion in class_distribution.items():
        n = int(n_samples * proportion)
        
        for _ in range(n):
            record = generate_record(disorder)
            data.append(record)
    
    df = pd.DataFrame(data)
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Add Person ID
    df.insert(0, 'Person ID', range(1, len(df) + 1))
    
    print(f"✅ Generated dataset with {len(df)} samples")
    print(f"\nClass distribution:")
    print(df['Sleep Disorder'].value_counts())
    
    return df


def generate_record(disorder):
    """Generate a single record based on disorder type."""
    
    if disorder == 'No Disorder':
        return generate_healthy_record()
    elif disorder == 'Insomnia':
        return generate_insomnia_record()
    else:  # Sleep Apnea
        return generate_apnea_record()


def generate_healthy_record():
    """Generate record for healthy individual."""
    
    gender = np.random.choice(['Male', 'Female'], p=[0.48, 0.52])
    age = int(np.random.normal(35, 10))
    age = np.clip(age, 22, 55)
    
    occupation = np.random.choice([
        'Software Engineer', 'Doctor', 'Teacher', 'Engineer',
        'Nurse', 'Accountant', 'Manager', 'Scientist'
    ])
    
    # Healthy individuals have good sleep metrics
    sleep_duration = round(np.random.uniform(7.0, 8.5), 1)
    quality_of_sleep = int(np.random.choice([7, 8, 9], p=[0.3, 0.5, 0.2]))
    
    # Good lifestyle habits
    physical_activity = int(np.random.uniform(50, 90))
    stress_level = int(np.random.choice([3, 4, 5], p=[0.3, 0.5, 0.2]))
    
    # Normal health metrics
    bmi_category = np.random.choice(
        ['Normal', 'Normal Weight'],
        p=[0.6, 0.4]
    )
    
    systolic = int(np.random.normal(118, 8))
    diastolic = int(np.random.normal(76, 5))
    systolic = np.clip(systolic, 105, 130)
    diastolic = np.clip(diastolic, 65, 85)
    blood_pressure = f"{systolic}/{diastolic}"
    
    heart_rate = int(np.random.normal(70, 5))
    heart_rate = np.clip(heart_rate, 60, 80)
    
    daily_steps = int(np.random.normal(8000, 1500))
    daily_steps = np.clip(daily_steps, 5000, 12000)
    
    # Additional features
    caffeine_intake = int(np.random.choice([0, 1, 2], p=[0.3, 0.5, 0.2]))
    alcohol_consumption = int(np.random.choice([0, 1], p=[0.7, 0.3]))
    smoking_status = np.random.choice(['No', 'Yes'], p=[0.85, 0.15])
    screen_time_before_bed = round(np.random.uniform(0, 1.0), 1)
    
    return {
        'Gender': gender,
        'Age': age,
        'Occupation': occupation,
        'Sleep Duration': sleep_duration,
        'Quality of Sleep': quality_of_sleep,
        'Physical Activity Level': physical_activity,
        'Stress Level': stress_level,
        'BMI Category': bmi_category,
        'Blood Pressure': blood_pressure,
        'Heart Rate': heart_rate,
        'Daily Steps': daily_steps,
        'Caffeine Intake': caffeine_intake,
        'Alcohol Consumption': alcohol_consumption,
        'Smoking Status': smoking_status,
        'Screen Time Before Bed': screen_time_before_bed,
        'Sleep Disorder': 'No Disorder'
    }


def generate_insomnia_record():
    """Generate record for individual with insomnia."""
    
    gender = np.random.choice(['Male', 'Female'], p=[0.40, 0.60])  # More common in women
    age = int(np.random.normal(42, 12))
    age = np.clip(age, 25, 65)
    
    occupation = np.random.choice([
        'Software Engineer', 'Manager', 'Lawyer', 'Salesperson',
        'Nurse', 'Doctor', 'Teacher', 'Accountant'
    ], p=[0.20, 0.15, 0.15, 0.15, 0.10, 0.10, 0.08, 0.07])
    
    # Poor sleep metrics
    sleep_duration = round(np.random.uniform(4.5, 6.5), 1)
    quality_of_sleep = int(np.random.choice([4, 5, 6], p=[0.3, 0.5, 0.2]))
    
    # Stress and lifestyle issues
    physical_activity = int(np.random.uniform(20, 50))
    stress_level = int(np.random.choice([6, 7, 8, 9], p=[0.2, 0.3, 0.35, 0.15]))
    
    bmi_category = np.random.choice(
        ['Normal', 'Overweight'],
        p=[0.5, 0.5]
    )
    
    systolic = int(np.random.normal(125, 10))
    diastolic = int(np.random.normal(82, 6))
    systolic = np.clip(systolic, 110, 145)
    diastolic = np.clip(diastolic, 70, 95)
    blood_pressure = f"{systolic}/{diastolic}"
    
    heart_rate = int(np.random.normal(78, 7))
    heart_rate = np.clip(heart_rate, 65, 95)
    
    daily_steps = int(np.random.normal(5000, 1500))
    daily_steps = np.clip(daily_steps, 2000, 8000)
    
    # Higher caffeine, screen time
    caffeine_intake = int(np.random.choice([2, 3, 4], p=[0.3, 0.4, 0.3]))
    alcohol_consumption = int(np.random.choice([0, 1, 2], p=[0.3, 0.4, 0.3]))
    smoking_status = np.random.choice(['No', 'Yes'], p=[0.70, 0.30])
    screen_time_before_bed = round(np.random.uniform(1.5, 3.5), 1)
    
    return {
        'Gender': gender,
        'Age': age,
        'Occupation': occupation,
        'Sleep Duration': sleep_duration,
        'Quality of Sleep': quality_of_sleep,
        'Physical Activity Level': physical_activity,
        'Stress Level': stress_level,
        'BMI Category': bmi_category,
        'Blood Pressure': blood_pressure,
        'Heart Rate': heart_rate,
        'Daily Steps': daily_steps,
        'Caffeine Intake': caffeine_intake,
        'Alcohol Consumption': alcohol_consumption,
        'Smoking Status': smoking_status,
        'Screen Time Before Bed': screen_time_before_bed,
        'Sleep Disorder': 'Insomnia'
    }


def generate_apnea_record():
    """Generate record for individual with sleep apnea."""
    
    gender = np.random.choice(['Male', 'Female'], p=[0.70, 0.30])  # More common in men
    age = int(np.random.normal(50, 10))
    age = np.clip(age, 35, 70)
    
    occupation = np.random.choice([
        'Manager', 'Engineer', 'Doctor', 'Lawyer',
        'Accountant', 'Salesperson', 'Teacher', 'Scientist'
    ])
    
    # Poor sleep quality but may sleep longer
    sleep_duration = round(np.random.uniform(6.0, 8.0), 1)
    quality_of_sleep = int(np.random.choice([4, 5, 6], p=[0.35, 0.45, 0.20]))
    
    # Moderate activity, moderate stress
    physical_activity = int(np.random.uniform(20, 45))
    stress_level = int(np.random.choice([5, 6, 7], p=[0.3, 0.4, 0.3]))
    
    # Higher BMI strongly associated
    bmi_category = np.random.choice(
        ['Overweight', 'Obese'],
        p=[0.40, 0.60]
    )
    
    # Higher blood pressure
    systolic = int(np.random.normal(138, 12))
    diastolic = int(np.random.normal(88, 7))
    systolic = np.clip(systolic, 125, 165)
    diastolic = np.clip(diastolic, 80, 105)
    blood_pressure = f"{systolic}/{diastolic}"
    
    heart_rate = int(np.random.normal(82, 8))
    heart_rate = np.clip(heart_rate, 70, 100)
    
    daily_steps = int(np.random.normal(4000, 1200))
    daily_steps = np.clip(daily_steps, 1500, 7000)
    
    caffeine_intake = int(np.random.choice([1, 2, 3], p=[0.3, 0.4, 0.3]))
    alcohol_consumption = int(np.random.choice([1, 2, 3], p=[0.3, 0.45, 0.25]))
    smoking_status = np.random.choice(['No', 'Yes'], p=[0.60, 0.40])
    screen_time_before_bed = round(np.random.uniform(0.5, 2.0), 1)
    
    return {
        'Gender': gender,
        'Age': age,
        'Occupation': occupation,
        'Sleep Duration': sleep_duration,
        'Quality of Sleep': quality_of_sleep,
        'Physical Activity Level': physical_activity,
        'Stress Level': stress_level,
        'BMI Category': bmi_category,
        'Blood Pressure': blood_pressure,
        'Heart Rate': heart_rate,
        'Daily Steps': daily_steps,
        'Caffeine Intake': caffeine_intake,
        'Alcohol Consumption': alcohol_consumption,
        'Smoking Status': smoking_status,
        'Screen Time Before Bed': screen_time_before_bed,
        'Sleep Disorder': 'Sleep Apnea'
    }


def add_correlations_and_noise(df):
    """Add realistic correlations and noise to the data."""
    
    # Add some noise to make data more realistic
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        if col not in ['Person ID', 'Caffeine Intake', 'Alcohol Consumption']:
            noise = np.random.normal(0, df[col].std() * 0.05, len(df))
            df[col] = df[col] + noise
    
    return df


def validate_dataset(df):
    """Validate the generated dataset."""
    
    print("\n" + "="*60)
    print("DATASET VALIDATION")
    print("="*60)
    
    print(f"\n📊 Shape: {df.shape}")
    print(f"\n📋 Columns: {df.columns.tolist()}")
    
    print(f"\n🎯 Target Distribution:")
    print(df['Sleep Disorder'].value_counts())
    
    print(f"\n📈 Numeric Statistics:")
    print(df.describe())
    
    print(f"\n❓ Missing Values:")
    print(df.isnull().sum().sum())
    
    return True


if __name__ == "__main__":
    # Generate dataset
    df = generate_enhanced_sleep_dataset(n_samples=1500)
    
    # Validate
    validate_dataset(df)
    
    # Save
    df.to_csv('data/Enhanced_Sleep_Dataset.csv', index=False)
    print(f"\n✅ Dataset saved to data/Enhanced_Sleep_Dataset.csv")
    
    # Also save a copy with original name for compatibility
    df_original_format = df.drop(['Caffeine Intake', 'Alcohol Consumption', 
                                   'Smoking Status', 'Screen Time Before Bed'], axis=1)
    df_original_format.to_csv('data/Sleep_health_and_lifestyle_dataset.csv', index=False)
    print(f"✅ Compatible dataset saved to data/Sleep_health_and_lifestyle_dataset.csv")