# Putting the app online

| Part | Where | Cost for a demo |
|---|---|---|
| Web app | Vercel, Hobby plan | $0 |
| API | AWS Lambda | $0, and a few cents a month to store the last 5 versions |
| Database | Neon, Free plan | $0 |
| Answers | OpenAI | each question costs a little, up to the limit you set |

Do these steps once, in this order. After that, every merge to `main` goes online by itself.

## 1. OpenAI
1. Create a project for the demo and an API key in it.
2. In the project's settings, open **Limits**, set a low **Monthly spend limit** and turn on **Enforce a hard limit**.

## 2. Neon
1. Create a project in **AWS US East 1 (N. Virginia)**, the region the API runs in.
2. Click **Connect**, turn **Connection pooling** off and keep the page open for its host, user and password.
3. Make up two passwords, `CHAT_APP_PASSWORD` and `HR_READER_PASSWORD`. Run this twice:
   ```bash
   openssl rand -hex 24
   ```
4. Load the data from your computer, with those values filled in and `OPENAI_API_KEY` in your `.env`:
   ```bash
   POSTGRES_HOST=ep-... POSTGRES_PORT=5432 POSTGRES_DB=neondb POSTGRES_SSLMODE=verify-full \
   POSTGRES_USER=neondb_owner POSTGRES_PASSWORD=... \
   CHAT_APP_PASSWORD=... HR_READER_PASSWORD=... \
   python app/scripts/ingest_docs.py
   ```
   Run it again after a file in `resources/data` changes. A merge doesn't do this.

## 3. AWS
1. Create an account on the **paid plan**. AWS closes accounts on its free plan after 6 months. The free monthly amounts are the same on both.
2. Switch the region at the top right to **US East (N. Virginia)**.
3. Open **CloudFormation**, choose **Create stack** with new resources, and upload [`aws.yml`](aws.yml).
4. Name the stack `finsolve-chat` and fill in the form. Leave **ImageTag** empty and **WebAddress** as it is.
5. Tick the box that lets the stack create IAM roles and submit.
6. AWS sends an email to confirm the address for alerts. Click its link, or no alerts will come.

## 4. GitHub
1. In AWS, copy **DeployRole** from the stack's **Outputs** tab.
2. In the repo, open **Settings > Secrets and variables > Actions** and add it as a secret named `AWS_DEPLOY_ROLE`.
3. Open **Actions > Tests and deploy** and click **Run workflow** on `main`.
4. When it's green, the **Outputs** tab in AWS also shows **ApiUrl**.

## 5. Vercel
1. Import the repo and set **Root Directory** to `web`.
2. Add the environment variable `NEXT_PUBLIC_API_URL` with the **ApiUrl** from step 4, and deploy. The address goes into the pages while they are built, so a later change needs a new deploy.
3. Copy the address of the finished web app.
4. In AWS, open the stack, choose **Update** with the existing template and put that address in **WebAddress**. Until then, the browser blocks its calls to the API.

Open the web app and try both buttons.

## Later
- **Change a setting**, like the daily limit or a key: update the stack the same way as in step 5.4. A daily limit of 0 pauses the chat.
- **Change `aws.yml`:** a merge can update the app's own part. For the roles, alerts and storage, upload the new file with **Update** in AWS.
- **An alert arrived:** the reason is in **CloudWatch > Log groups > /aws/lambda/finsolve-chat**.
- **Take it offline:** delete the stack in AWS, the project in Neon and the project in Vercel.
