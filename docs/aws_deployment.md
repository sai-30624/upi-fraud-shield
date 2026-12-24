# Deploying UPI Fraud Shield on AWS

Two options. Option A is the quickest way to get a public demo link; Option B is the
SageMaker route covered in the AWS Certified Machine Learning Engineer – Associate exam.

## Option A: Container on AWS App Runner (simplest)

1. Build and push the image to Amazon ECR:
   ```bash
   aws ecr create-repository --repository-name upi-fraud-shield
   aws ecr get-login-password --region ap-south-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com
   docker build -t upi-fraud-shield .
   docker tag upi-fraud-shield:latest <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/upi-fraud-shield:latest
   docker push <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/upi-fraud-shield:latest
   ```
2. In the App Runner console: **Create service → Container registry → Amazon ECR**, pick the image, set port **8000**.
3. App Runner gives you an HTTPS URL. Open `<url>/docs` to try the API.

## Option B: Amazon SageMaker

| Step | AWS service | What to do |
| --- | --- | --- |
| Store data | Amazon S3 | Upload `data/transactions.csv` to an S3 bucket |
| Train | SageMaker Training Job (scikit-learn container) | Run `upi_shield/train.py` as the entry point; model artifact is saved to S3 |
| Register | SageMaker Model Registry | Register the model version with its `reports/metrics.json` |
| Serve | SageMaker real-time endpoint | Deploy behind an endpoint; `scorer.py` logic goes in the inference script |
| Monitor | SageMaker Model Monitor + CloudWatch | Track data drift (e.g. new fraud patterns) and latency |
| Retrain | SageMaker Pipelines + EventBridge | Retrain weekly on new labelled fraud reports |

Note: the live feature store (`FeatureState`) is in memory in this project. In production it
would move to a low-latency store such as Amazon ElastiCache (Redis) or SageMaker Feature Store
(online store), so every API instance sees the same customer history.
