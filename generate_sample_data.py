import os
import pandas as pd
import random

def generate_data(num_samples=1000):
    os.makedirs('data', exist_ok=True)
    
    positive_texts = [
        "I absolutely love this new feature! It works perfectly.",
        "Great job on the presentation today, so proud of the team.",
        "The weather is amazing! ☀️ Perfect day for a walk.",
        "Just had the best coffee of my life. Highly recommended!",
        "Thank you for your excellent customer service.",
        "I'm feeling very happy and productive today.",
        "This is exactly what I was looking for. Brilliant!",
        "Congratulations on your graduation! Well deserved.",
        "Such a wonderful experience, I will definitely come back.",
        "Can't wait for the weekend, going to be awesome! 🎉"
    ]
    
    negative_texts = [
        "I hate when my internet goes down in the middle of a meeting.",
        "This product is terrible. It broke after one use.",
        "Very disappointed with the service today. Never going back.",
        "Why is it so cold? I can't stand this weather.",
        "I'm so stressed and exhausted. Need a break.",
        "Worst customer support ever. They hung up on me.",
        "My flight got delayed again. This is so frustrating.",
        "The food was cold and tasteless. Do not recommend.",
        "I'm completely stuck on this bug, it's making me angry.",
        "This app crashes all the time. Please fix it!"
    ]
    
    data = []
    
    # Generate Positive samples (Target = 4)
    for _ in range(num_samples // 2):
        text = random.choice(positive_texts) + " " + " ".join(random.choices(["!", ".", " :)", " #good", " @user"], k=2))
        data.append({'target': 4, 'text': text})
        
    # Generate Negative samples (Target = 0)
    for _ in range(num_samples // 2):
        text = random.choice(negative_texts) + " " + " ".join(random.choices([".", " :(", " #bad", " @support"], k=2))
        data.append({'target': 0, 'text': text})
        
    # Shuffle the data
    random.shuffle(data)
    
    df = pd.DataFrame(data)
    
    output_path = os.path.join('data', 'sentiment140.csv')
    df.to_csv(output_path, index=False)
    print(f"Sample data generated successfully at {output_path} with {len(df)} records.")

if __name__ == "__main__":
    print("Generating sample Sentiment140 dataset...")
    generate_data(2000)
