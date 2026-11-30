# AWS reference architecture (Terraform / OpenTofu)

A complete ECS Fargate deployment of the API. It is validated and tested in CI with mocked
providers (`tofu test`); it has not been applied to a live AWS account by this repository.

```mermaid
flowchart LR
    user((Client)) -->|HTTPS| alb[ALB<br/>public subnets]
    alb -->|8000| api[ECS Fargate API<br/>private subnets, autoscaled]
    api -->|5432 TLS, role rag_app| rds[(RDS PostgreSQL 16 + pgvector<br/>private, encrypted)]
    migrate[migrate task<br/>owner role] --> rds
    api -.-> sm[Secrets Manager]
    api -.-> cw[CloudWatch Logs + alarms]
    api -->|NAT| providers[Model providers]
```

| File | What it creates |
| --- | --- |
| `network.tf` | VPC, public and private subnets across 2-3 AZs, NAT (shared or per AZ), S3 gateway endpoint, security groups (internet → ALB → API → database only) |
| `database.tf` | RDS PostgreSQL 16 (encrypted, private, TLS enforced, Multi-AZ optional, backups, deletion protection), RDS-managed master password, generated app/JWT/audit secrets in Secrets Manager |
| `iam.tf` | ECS execution role (pull image, write logs, read only the injected secrets) and empty task roles |
| `ecs.tf` | ECR (immutable tags, scan on push), cluster, API service with circuit-breaker rollback, one-off migrate task, CPU and request-count autoscaling |
| `alb.tf` | Load balancer, readiness-checked target group, HTTPS (TLS 1.2+/1.3) with HTTP redirect when a certificate is set |
| `monitoring.tf` | Log groups, SNS alarm topic, alarms for 5xx, p95 latency, unhealthy targets, API CPU, database CPU and storage |

## Tenant isolation

The API never connects as the schema owner. The `migrate` task runs
`scripts/bootstrap_database.py` as the RDS master user: it applies the Alembic migrations
(including Row-Level Security) and creates the `rag_app` role with DML grants only. The API's
`APP_DATABASE_URL` uses `rag_app`, so RLS applies, and the API refuses to start in production
if its role could bypass RLS.

## Deploy

```bash
cd infra/terraform
terraform init -backend-config=...            # remote, encrypted, versioned state
terraform apply -var-file=staging.tfvars

# Build and push the image
aws ecr get-login-password | docker login --username AWS --password-stdin "$(terraform output -raw ecr_repository_url)"
docker build -t "$(terraform output -raw ecr_repository_url):v1" ../..
docker push "$(terraform output -raw ecr_repository_url):v1"
terraform apply -var-file=staging.tfvars -var image_tag=v1

# Once per release, before the service rolls: migrate and configure the app role
aws ecs run-task --cluster "$(terraform output -raw ecs_cluster_name)" \
  --task-definition "$(terraform output -raw migrate_task_definition)" --launch-type FARGATE \
  --network-configuration "$(terraform output -raw migrate_run_task_network)"
```

`prod.tfvars` needs a real ACM certificate ARN. Generated secrets are stored in Terraform
state, so the state bucket must be private, encrypted and versioned.

## Test

```bash
tofu init -backend=false && tofu validate && tofu test     # or terraform
```

The tests plan the dev and production configurations against mocked AWS providers and check
the properties that matter: subnets belong to this VPC, the database is private and encrypted,
secrets are injected by reference, the API uses the non-owner role over TLS, tasks have no
public IPs, deployments roll back, production is Multi-AZ with HTTPS only.

## Not included

ElastiCache (set `APP_REDIS_URL` via `app_environment` to share rate limits across tasks), WAF,
a custom domain/Route 53 record, VPC interface endpoints instead of NAT, and CI/CD that runs
the migrate task automatically.
