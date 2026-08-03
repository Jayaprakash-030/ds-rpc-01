# FinSolve Secure Chat (Next.js)

Internal RBAC chat UI for the FinSolve FastAPI backend.

## Setup

```bash
cd web
cp .env.example .env.local
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

Set `NEXT_PUBLIC_API_URL` to your API base (default `http://localhost:8000`).

## Production

```bash
npm run build
npm start
```

Or build the Docker image from this directory:

```bash
docker build -t finsolve-web .
docker run --rm -p 3000:3000 -e NEXT_PUBLIC_API_URL=http://host.docker.internal:8000 finsolve-web
```

Note: `NEXT_PUBLIC_*` values are baked in at build time for the browser client.
