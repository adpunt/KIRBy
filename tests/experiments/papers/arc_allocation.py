"""Read the memory Slurm reports for one running ARC interactive job."""
import re
import socket
import subprocess


def memory_mb(value):
    match = re.fullmatch(r'(\d+)([MGT]?)', value.upper())
    return int(match[1]) * {'G': 1024, 'T': 1048576}.get(match[2], 1) if match else 0


def interactive_memory_mb(job):
    """Some ARC sessions have neither Slurm memory variables nor AllocTRES."""
    if not re.fullmatch('[1-9][0-9]*', job):
        raise ValueError('Cannot verify the interactive ARC allocation without a job ID')
    command = ['squeue', '-h', '-j', job, '-o', '%i|%P|%T|%D|%m|%N']
    error = f'Cannot verify the memory of interactive ARC allocation {job}'
    try:
        result = subprocess.check_output(command, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(error) from exc
    lines = result.strip().splitlines()
    fields = [part.strip() for part in lines[0].split('|')] if len(lines) == 1 else []
    if (len(fields) != 6 or fields[:4] != [job, 'interactive', 'RUNNING', '1']
            or fields[5].split('.')[0] != socket.gethostname().split('.')[0]
            or not memory_mb(fields[4])):
        raise ValueError(error)
    return memory_mb(fields[4])
