#!/usr/bin/env python3
"""Run a command in the compiler image, where the runner was given its resources: on glocal, else on the runner itself.

    in_image.py ID IMAGE:COMMIT OUT [BASELINE] -- COMMAND...
    in_image.py stop ID      (what a cancelled job left behind)

COMMAND starts in the compiler's checkout and writes to /out, which is OUT here; BASELINE is at /baseline, and {cpus} in
an argument is the number of CPUs it has. It exits as COMMAND does, wherever that ran.

glocal is an x86 cluster that takes requests through a gate over ssh (GLOCAL_TARGET, GLOCAL_KEY, GLOCAL_KNOWN_HOSTS). A
runner started because glocal had room has GHR_GLOCAL_JOB, a job that holds GHR_GLOCAL_CPUS CPUs and GHR_GLOCAL_MEM_G GB
there and waits for the command; the runner itself is too small to run it. glocal's nodes have no internet. The gate
keeps the base image (setup/Dockerfile's base) as ptb-base-<key>.sif, key being the start of its top layer's diff id;
the layers the compiler image has above it, ~50 MB, go with the command as its overlay.
"""
import io, json, os, platform, shlex, subprocess, sys, tarfile, tempfile, time, urllib.request

WAIT = 1800  # seconds, for what another machine makes
MINUTES = 60
CHECKOUT = "/workspace/pytorchsim-triton-compiler"
ACCEPT = "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"


def wait_for(what, get):
    end = time.time() + WAIT
    while (got := get()) is None:
        if time.time() > end:
            sys.exit(f"no {what} after {WAIT} s")
        time.sleep(15)
    return got


def jobfile(rid):
    return os.path.join(os.environ.get("RUNNER_TEMP", "/tmp"), f"{rid}.job")


def gate(request, **kw):
    with tempfile.TemporaryDirectory() as d:
        for f, v in (("key", "GLOCAL_KEY"), ("known_hosts", "GLOCAL_KNOWN_HOSTS")):
            with open(os.open(f"{d}/{f}", os.O_WRONLY | os.O_CREAT, 0o600), "w") as h:
                h.write(os.environ[v].strip() + "\n")
        kw.setdefault("stdin", subprocess.DEVNULL)
        ssh = ["ssh", "-i", f"{d}/key", "-o", f"UserKnownHostsFile={d}/known_hosts"]
        for o in ("IdentitiesOnly=yes", "StrictHostKeyChecking=yes", "BatchMode=yes", "ConnectTimeout=20",
                  "LogLevel=ERROR"):
            ssh += ["-o", o]
        r = subprocess.run([*ssh, os.environ["GLOCAL_TARGET"], request], capture_output=True, **kw)
    if r.returncode == 0:
        return r.stdout
    # The last line is the refusal; the cluster's login banner stands ahead of it.
    print(f"glocal: {request.split()[0]}:", *r.stderr.decode(errors="replace").strip().splitlines()[-1:], flush=True)
    return None


def text(request):
    r = gate(request)
    return None if r is None else r.decode().strip()


def image(ref):
    """The image's config, and a function that gives the blob of its n-th layer, from the runners' own registry."""
    name, tag = ref.rsplit(":", 1)
    url = f"http://{os.environ['GHR_REGISTRY_LOCAL']}/v2/ci/{name.rsplit('/', 1)[-1]}"

    def get(path):
        r = urllib.request.Request(f"{url}/{path}", headers={"Accept": ACCEPT})
        return urllib.request.urlopen(r, timeout=120).read()

    def manifest():
        try:
            return json.loads(get(f"manifests/{tag}"))
        except OSError:
            return None

    m = wait_for(f"{tag} in the runners' registry", manifest)
    return json.loads(get(f"blobs/{m['config']['digest']}")), lambda n: get(f"blobs/{m['layers'][n]['digest']}")


def on_glocal(rid, ref, out, baseline, command):
    job, cpus, mem = (os.environ[f"GHR_GLOCAL_{v}"] for v in ("JOB", "CPUS", "MEM_G"))
    config, layer = image(f"{ref}-x64")
    sifs = [f"ptb-base-{d[7:19]}.sif" for d in config["rootfs"]["diff_ids"]]

    def find():
        kept = text("sifs") or ""
        return next((n for n, f in enumerate(sifs) if f in kept), None)

    base = wait_for("base image of this one on glocal", find)
    with tempfile.TemporaryDirectory() as work:
        over = f"{work}/overlay"
        os.mkdir(over)
        for n in range(base + 1, len(sifs)):
            blob = layer(n)
            with tarfile.open(fileobj=io.BytesIO(blob)) as t:
                if any("/.wh." in f"/{m.name}" for m in t):
                    sys.exit("a layer deletes files of the base image, which its overlay on glocal cannot")
            subprocess.run(["tar", "-xz", "--no-same-owner", "-C", over], input=blob, check=True)
        if baseline:
            subprocess.run(["cp", "-r", baseline, f"{over}/baseline"], check=True)
        env = "".join(f"export {shlex.quote(e)}\n" for e in config["config"].get("Env", []))
        with open(f"{work}/run.sh", "w") as f:
            f.write(f"#!/bin/bash\n{env}export HOME=/tmp\ncd {CHECKOUT}\nexec {shlex.join(command(cpus))}\n")
        os.chmod(f"{work}/run.sh", 0o755)
        tar = subprocess.Popen(["tar", "-c", "-C", work, "."], stdout=subprocess.PIPE)
        zstd = subprocess.Popen(["zstd", "-qc"], stdin=tar.stdout, stdout=subprocess.PIPE)
        if gate(f"put {rid}", stdin=zstd.stdout) is None or zstd.wait() or tar.wait():
            sys.exit("the files could not be sent to glocal")

    run = f"{rid} {sifs[base]} run.sh"
    if text(f"run {job} {run}") is None:  # it waited too long for this: another of its size
        job = wait_for("place on glocal", lambda: text(f"hold {rid} {cpus} {mem} {MINUTES} 600") or None).split()[-1]
        with open(jobfile(rid), "w") as f:
            f.write(job)
        wait_for("node on glocal", lambda: text(f"run {job} {run}"))
    print(f"glocal: job {job}, {cpus} CPUs, {mem} GB", flush=True)

    silent = 0
    while "|" not in (s := text(f"status {job}") or ""):
        silent = 0 if s else silent + 1
        if silent > 20:
            sys.exit("the gate of glocal stopped answering")
        time.sleep(10)
    print(f"glocal: {s}", flush=True)
    state, code = s.split("|")[:2]
    with tempfile.TemporaryDirectory() as back:
        got = gate(f"fetch {rid}")
        if got is None:
            sys.exit("the results could not be fetched from glocal")
        got = subprocess.run(["zstd", "-dqc"], input=got, stdout=subprocess.PIPE, check=True).stdout
        subprocess.run(["tar", "-x", "--no-same-owner", "-C", back], input=got, check=True)
        subprocess.run(["cp", "-r", f"{back}/out/.", out], check=True)
        for f in sorted(os.listdir(back)):
            if f.startswith("slurm-"):
                print(open(f"{back}/{f}", errors="replace").read(), flush=True)
    return int(code.split(":")[0]) or int(state != "COMPLETED")


def here(rid, ref, out, baseline, command):
    ref += "-arm64" if platform.machine() == "aarch64" else "-x64"
    wait_for(ref, lambda: None if subprocess.run(["docker", "pull", ref]).returncode else ref)
    mounts = ["-v", f"{os.path.abspath(out)}:/out"]
    if baseline:
        mounts += ["-v", f"{os.path.abspath(baseline)}:/baseline:ro"]
    n = len(os.sched_getaffinity(0))
    user = f"{os.getuid()}:{os.getgid()}"
    return subprocess.run(["docker", "run", "--rm", "--name", rid, "--cpus", str(n), "-u", user, "-e", "HOME=/tmp",
                           *mounts, "-w", CHECKOUT, ref, *command(n)]).returncode


def stop(rid):
    subprocess.run(["docker", "rm", "-f", rid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if job := os.environ.get("GHR_GLOCAL_JOB"):
        jobs = [job]
        if os.path.exists(jobfile(rid)):
            with open(jobfile(rid)) as f:
                jobs.append(f.read())
        for job in jobs:
            if "|" not in (text(f"status {job}") or ""):  # not ended
                text(f"cancel {job}")
        text(f"clean {rid}")


def main():
    if sys.argv[1] == "stop":
        return stop(sys.argv[2])
    cut = sys.argv.index("--")
    rid, ref, out, *baseline = sys.argv[1:cut]
    os.makedirs(out, exist_ok=True)
    run = on_glocal if os.environ.get("GHR_GLOCAL_JOB") else here
    sys.exit(run(rid, ref, out, baseline[0] if baseline else None,
                 lambda n: [w.replace("{cpus}", str(n)) for w in sys.argv[cut + 1:]]))


if __name__ == "__main__":
    main()
