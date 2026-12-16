# SageMaker runs (optional)

Trains one approach on AWS instead of your computer. **Every submitted job costs money.**

The lab does not know this folder exists: it has its own dependencies, the app has no button for it, and nothing here starts by itself. A paid job needs both the word `submit` and the job name typed by a person.

## Is it worth it?

Usually not. These networks are small and train within seconds to minutes on a normal CPU. It is here for comparing hardware, as in Circle Dot, and for long runs with thousands of cars.

## Setup

```sh
cd cloud
cp .env.example .env    # fill in ROLE_ARN and BUCKET, and how you log in
```

You need permission and quota for the instance (default `ml.g4dn.xlarge` in `eu-north-1`). For another region, change `REGION` and `IMAGE` together.

## Use

```sh
uv run launch.py preview ppo --level 6 --minutes 10 --set cars=2048   # contacts nobody
uv run launch.py submit  ppo --level 6 --minutes 10 --set cars=2048   # one paid job, asks first
uv run launch.py fetch   JOB_NAME                                     # result goes to ../runs
```

Afterwards the run shows up on the Compare page like any other.

- A job stops by itself after the training time plus 15 minutes. That limits the time, it is not a price limit.
- Closing the terminal does not stop a job. Do that in the SageMaker console.
- The files in S3 stay there until you delete them.
- Uploaded is only the lab's code. No `.env`, no runs.

## State

Tested: the safety questions, the upload package, and the job's entry point on a local CPU. **Not tested: a real job and training on a GPU.** Start with `--minutes 1`.
