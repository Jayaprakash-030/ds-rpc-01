# Putting the app online

| Part | Where | Cost for a demo |
|---|---|---|
| Web app | Vercel, Hobby plan | $0 |
| API | AWS Lambda | $0, and a few cents a month to store the last 5 versions |
| Database | Neon, Free plan | $0 |
| Answers | OpenAI | each question costs a little, up to the limit you set |

Do these steps once, in this order. After that, every merge to `main` goes online by itself.

Keep a private note open while you go, for example in a password manager. The steps say what to put in it. None of it belongs in the repo.

## 1. OpenAI
1. On [platform.openai.com](https://platform.openai.com), create a new project for the demo, so its costs stay apart from your own.
2. Create an API key in that project. **Note:** the key. OpenAI shows it only once.
3. In the project's settings, open **Limits** and click **Edit spend limit**. Type a low **Monthly spend limit**, turn on **Enforce a hard limit** and save.

## 2. Neon
1. Sign up on [neon.com](https://neon.com) and create a project. Pick the region **AWS US East (N. Virginia)**, because the API runs there too.
2. Click **Connect** and turn **Connection pooling** off. The host then has no `-pooler` in it. **Note:** the host (`ep-...neon.tech`) and the password. The database should be `neondb` and the role `neondb_owner`.
3. Make two new passwords. Run this twice. **Note:** the first as `CHAT_APP_PASSWORD`, the second as `HR_READER_PASSWORD`.
   ```bash
   openssl rand -hex 24
   ```
4. Load the documents and the employee table from your computer. Open a terminal in the repo's folder with the virtual environment active, and put your four values in place of the dots:
   ```bash
   POSTGRES_HOST=... POSTGRES_PASSWORD=... \
   CHAT_APP_PASSWORD=... HR_READER_PASSWORD=... \
   POSTGRES_USER=neondb_owner POSTGRES_DB=neondb POSTGRES_PORT=5432 POSTGRES_SSLMODE=verify-full \
   python app/scripts/ingest_docs.py
   ```
   It uses the `OPENAI_API_KEY` in your `.env`, and ends with "Saved ... passages and the employees table in Postgres".

## 3. AWS
1. Get an account that is your own, not one of an employer, and that is on the **paid plan**. The free plan closes the account after 6 months, and the free monthly amounts are the same on both.
   - **You have an account:** sign in to the [AWS console](https://console.aws.amazon.com) as its owner (the root user) or as an administrator. If the **Cost and usage** box on the home page shows how many days are left, it's on the free plan: open [Upgrade plan](https://console.aws.amazon.com/billing/home?#/freetier/upgrade) and click **Upgrade account**. Your credits stay. An account from before July 15, 2025 doesn't have these plans, so there is nothing to upgrade.
   - **You don't:** use the [advanced sign-up](https://signin.aws.amazon.com/signup?request_type=register) and choose the paid plan. It asks for a card and a phone number, and can take up to a day to be ready.
2. In the console, switch the region at the top right to **US East (N. Virginia)**. Check it every time you come back: in another region, everything looks empty. If you can't choose N. Virginia, the account comes from AWS's newer, shorter sign-up, which picks the region for you. Then make a second account with the advanced sign-up above.
3. Search for **CloudFormation** at the top and open it. Click **Create stack > With new resources (standard)**.
4. Choose **Choose an existing template**, then **Upload a template file**, and pick `deploy/aws.yml` from the repo's folder. Click **Next**.
5. Name the stack `finsolve-chat` and fill in the form:

   | Field | What goes in |
   |---|---|
   | AlertEmail | your email address |
   | OpenAIKey | the key from step 1 |
   | NeonHost | the host from step 2 |
   | ChatAppPassword, HrReaderPassword | the two passwords from step 2 |
   | JwtSecretKey | a new one, from `openssl rand -hex 32` |
   | LangfusePublicKey, LangfuseSecretKey | your Langfuse keys, or empty for no tracing and no rating buttons |
   | AddGitHubSignIn | `true`. Only if **IAM > Identity providers** already lists `token.actions.githubusercontent.com`, choose `false` |
   | everything else | leave as it is |

6. Click **Next**. At the bottom of the next page, tick **I acknowledge that this template may create IAM resources**, then **Next** and **Submit**.
7. Wait until the stack says **CREATE_COMPLETE**. If it says something else, the **Events** tab shows the reason.
8. AWS sends an email to confirm your address for alerts. Click its link, or no alerts will come.

## 4. GitHub
1. In AWS, open the stack's **Outputs** tab and copy the value of **DeployRole**.
2. In the repo on GitHub, open **Settings > Secrets and variables > Actions** and click **New repository secret**. Name it `AWS_DEPLOY_ROLE` and paste the value.
3. Open the **Actions** tab, choose **Tests and deploy** on the left, click **Run workflow** and keep the branch `main`.
4. When it's green, reload the **Outputs** tab in AWS. **Note:** the value of **ApiUrl**. Open it with `ready` at the end: it should say `"status":"ready"`.

## 5. Vercel
1. Sign up on [vercel.com](https://vercel.com) with GitHub, on the Hobby plan. Click **Create New > Project** and **Import** next to this repo.
2. Click **Edit** next to **Root Directory** and choose `web`.
3. Under **Environment Variables**, add `NEXT_PUBLIC_API_URL` with the **ApiUrl** from step 4. Then click **Deploy**. The address goes into the pages while they are built, so after a change here you have to deploy again.
4. Open the project and copy its address under **Domains**, like `https://my-chat.vercel.app`. The longer address of a single deployment doesn't work.
5. Tell the API that this address may call it. In AWS, open the stack, click **Update**, choose **Use existing template** and click **Next**. Put the address in **WebAddress** and change nothing else: the hidden fields keep their values as long as **Use existing value** is ticked. Then **Next**, tick the same box as before, **Next** and **Update stack**.
6. When the stack says **UPDATE_COMPLETE**, open the web app and try each role's button.

After a quiet time, the first answer takes a few seconds longer, because the API and the database have to wake up.

## Later
- **Change a setting**, like the daily limit or a key: update the stack as in step 5.5. A daily limit of 0 pauses the chat.
- **A file in `resources/data` or the way it is split changed:** load the data again as in step 2.4. A merge doesn't do this.
- **Logins with a password:** put them in **AuthUsersJson**, like `AUTH_USERS_JSON` in `.env` but without the single quotes around it.
- **`aws.yml` changed:** a merge can update the app's own part. If it changes the roles, alerts or storage, update the stack yourself before you merge: as in step 5.5, but choose **Replace existing template** and upload the new file.
- **An alert arrived:** the reason is in **CloudWatch > Log groups > /aws/lambda/finsolve-chat**.
- **Take it offline:** delete the stack in AWS, the project in Neon and the project in Vercel.
