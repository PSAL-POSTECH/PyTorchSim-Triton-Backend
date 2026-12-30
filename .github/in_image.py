#!/usr/bin/env python3
"""Run a command in the compiler image, on whichever machine takes it: glocal, else the runner itself.

    in_image.py ID IMAGE:COMMIT OUT [BASELINE] -- COMMAND...
    in_image.py stop ID      (what a cancelled job left behind)

COMMAND starts in the compiler's checkout and writes to /out, which is OUT here; BASELINE is at /baseline, and {cpus} in
an argument is the number of CPUs it has. It exits as COMMAND does, wherever that ran.

glocal is an x86 cluster that takes jobs through a gate over ssh (GLOCAL_TARGET, GLOCAL_KEY, GLOCAL_KNOWN_HOSTS). Its
nodes have no internet. The gate keeps the base image (setup/Dockerfile's base) as ptb-base-<key>.sif, key being the
start of its top layer's diff id; the layers the compiler image has above it, ~50 MB, go with the job as its overlay.
"""
import io, json, os, platform, re, shlex, subprocess, sys, tarfile, tempfile, time, urllib.request

CPUS, MEM_GB, MINUTES = 16, 32, 60
IMAGE_WAIT, START_WAIT = 1800, 60  # seconds
CHECKOUT = "/workspace/pytorchsim-triton-compiler"
ACCEPT = "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"


class NotTaken(Exception):
    pass


def jobfile(rid):
    return os.path.join(os.environ.get("RUNNER_TEMP", "/tmp"), f"{rid}.job")


def gate(request, **kw):
    with tempfile.TemporaryDirectory() as d:
        for f, v in (("key", "GLOCAL_KEY"), ("known_hosts", "GLOCAL_KNOWN_HOSTS")):
            with open(os.open(f"{d}/{f}", os.O_WRONLY | os.O_CREAT, 0o600), "w") as h:
                h.write(os.environ[v].strip() + "\n")
        kw.setdefault("stdin", subprocess.DEVNULL)
        ssh = ["ssh", "-i", f"{d}/key", "-o", f"UserKnownHostsFile={d}/known_hosts"]
        for o in ("IdentitiesOnly=yes", "StrictHostKeyChecking=yes", "BatchMode=yes", "ConnectTimeout=20", "LogLevel=ERROR"):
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
        return urllib.request.urlopen(urllib.request.Request(f"{url}/{path}", headers={"Accept": ACCEPT}), timeout=120).read()

    end = time.time() + IMAGE_WAIT
    while True:
        try:
            m = json.loads(get(f"manifests/{tag}"))
            break
        except OSError as e:
            if time.time() > end:
                raise NotTaken(f"no {tag} in the runners' registry ({e})")
            time.sleep(15)
    return json.loads(get(f"blobs/{m['config']['digest']}")), lambda n: get(f"blobs/{m['layers'][n]['digest']}")


def on_glocal(rid, ref, out, baseline, command):
    if not (os.environ.get("GLOCAL_TARGET") and os.environ.get("GHR_REGISTRY_LOCAL")):
        raise NotTaken("not set up for this job")
    sifs = text("sifs")
    if sifs is None:
        raise NotTaken("the gate does not answer")
    config, layer = image(f"{ref}-x64")
    ids = config["rootfs"]["diff_ids"]
    base = next((n for n, d in enumerate(ids) if f"ptb-base-{d[7:19]}.sif" in sifs), None)
    if base is None:
        raise NotTaken("it does not have this image's base")

    with tempfile.TemporaryDirectory() as work:
        over = f"{work}/overlay"
        os.mkdir(over)
        for n in range(base + 1, len(ids)):
            blob = layer(n)
            with tarfile.open(fileobj=io.BytesIO(blob)) as t:
                if any("/.wh." in f"/{m.name}" for m in t):
                    raise NotTaken("a layer deletes files of the base")
            subprocess.run(["tar", "-xz", "--no-same-owner", "-C", over], input=blob, check=True)
        if baseline:
            subprocess.run(["cp", "-r", baseline, f"{over}/baseline"], check=True)
        env = "".join(f"export {shlex.quote(e)}\n" for e in config["config"].get("Env", []))
        with open(f"{work}/run.sh", "w") as f:
            f.write(f"#!/bin/bash\n{env}export HOME=/tmp\ncd {CHECKOUT}\nexec {shlex.join(command(CPUS))}\n")
        os.chmod(f"{work}/run.sh", 0o755)
        tar = subprocess.Popen(["tar", "-c", "-C", work, "."], stdout=subprocess.PIPE)
        zstd = subprocess.Popen(["zstd", "-qc"], stdin=tar.stdout, stdout=subprocess.PIPE)
        if gate(f"put {rid}", stdin=zstd.stdout) is None or zstd.wait() or tar.wait():
            raise NotTaken("the files could not be sent")

    submit = f"submit {rid} ptb-base-{ids[base][7:19]}.sif {CPUS} {MEM_GB} {MINUTES} run.sh"
    end = time.time() + START_WAIT
    while not (job := re.findall(r"\d+", text(submit) or "")):
        if time.time() > end:
            raise NotTaken("no slot")
        time.sleep(20)
    with open(jobfile(rid), "w") as f:
        f.write(job[-1])
    print(f"glocal: job {job[-1]}", flush=True)

    began, silent = time.time(), 0
    while "|" not in (s := text(f"status {job[-1]}") or ""):
        silent = 0 if s else silent + 1
        if silent > 20:
            raise NotTaken("the gate stopped answering")
        if "PENDING" in s and time.time() - began > START_WAIT:
            raise NotTaken("the job did not start")
        time.sleep(10)
    print(f"glocal: {s}", flush=True)
    state, code = s.split("|")[:2]
    if state not in ("COMPLETED", "FAILED"):  # cancelled, or out of the time or the memory asked for
        raise NotTaken(f"the job ended as {state}")
    with tempfile.TemporaryDirectory() as back:
        got = gate(f"fetch {rid}")
        if got is None:
            raise NotTaken("the results could not be fetched")
        got = subprocess.run(["zstd", "-dqc"], input=got, stdout=subprocess.PIPE, check=True).stdout
        subprocess.run(["tar", "-x", "--no-same-owner", "-C", back], input=got, check=True)
        subprocess.run(["cp", "-r", f"{back}/out/.", out], check=True)
        for f in sorted(os.listdir(back)):
            if f.startswith("slurm-"):
                print(open(f"{back}/{f}", errors="replace").read(), flush=True)
    return int(code.split(":")[0]) or int(state != "COMPLETED")


def here(rid, ref, out, baseline, command):
    ref += "-arm64" if platform.machine() == "aarch64" else "-x64"
    end = time.time() + IMAGE_WAIT
    while subprocess.run(["docker", "pull", ref]).returncode:
        if time.time() > end:
            sys.exit(f"no {ref}")
        time.sleep(20)
    mounts = ["-v", f"{os.path.abspath(out)}:/out"] + (["-v", f"{os.path.abspath(baseline)}:/baseline:ro"] if baseline else [])
    n = len(os.sched_getaffinity(0))
    return subprocess.run(["docker", "run", "--rm", "--name", rid, "--cpus", str(n), "-u", f"{os.getuid()}:{os.getgid()}",
                           "-e", "HOME=/tmp", *mounts, "-w", CHECKOUT, ref, *command(n)]).returncode


def stop(rid):
    subprocess.run(["docker", "rm", "-f", rid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.environ.get("GLOCAL_TARGET"):
        if os.path.exists(jobfile(rid)):
            with open(jobfile(rid)) as f:
                text(f"cancel {f.read()}")
            os.remove(jobfile(rid))
        text(f"clean {rid}")


def main():
    if sys.argv[1] == "stop":
        return stop(sys.argv[2])
    cut = sys.argv.index("--")
    rid, ref, out, *baseline = sys.argv[1:cut]
    a = rid, ref, out, baseline[0] if baseline else None, lambda n: [w.replace("{cpus}", str(n)) for w in sys.argv[cut + 1:]]
    os.makedirs(out, exist_ok=True)
    try:
        code = on_glocal(*a)
    except (NotTaken, OSError, subprocess.CalledProcessError, ValueError) as e:
        print(f"glocal: {e}; running on {platform.node()}", flush=True)
        stop(rid)
        code = here(*a)
    sys.exit(code)


if __name__ == "__main__":
    main()
