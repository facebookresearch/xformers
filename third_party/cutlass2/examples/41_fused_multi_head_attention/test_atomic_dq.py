"""Strict native-example regression gate for the optional FP32 atomic-dQ path.

Build the backward example with CUTLASS_FMHA_ENABLE_ATOMIC_DQ=1, then:
  python test_atomic_dq.py /path/to/backward_example
Require all three PASS lines; reject crashes/nonfinite output. Each worker owns
its native descendants so a timeout cannot leave an unbounded GPU child.
"""
import argparse
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import sys


def run_driver():
    import torch
    from piped_subprocess import PipedSubprocess

    class CheckedPipe(PipedSubprocess):
        def __enter__(self):
            self.subp = subprocess.Popen([self.binary], stdin=subprocess.PIPE,
                                         stderr=subprocess.PIPE, universal_newlines=True,
                                         bufsize=0)
            self.tempdir = self.tempdir_ctx.__enter__()
            self.file_counter = 0
            return self

        def write(self, *args):
            args = list(args)
            if 'repeat_count' in args:
                args[args.index('repeat_count') + 1] = 3
            return super().write(*args)

        def read(self):
            token = []
            while True:
                char = self.subp.stderr.read(1)
                if not char:
                    raise RuntimeError('Native driver closed its pipe before completing output')
                if char.isspace():
                    if token:
                        return ''.join(token)
                else:
                    token.append(char)

        def readTensor(self, *args):
            tensor = super().readTensor(*args)
            if not torch.isfinite(tensor).all():
                raise AssertionError('Nonfinite native gradient: ' + args[0])
            return tensor

        def __exit__(self, exc_type, exc_val, exc_tb):
            timed_out = False
            try:
                if exc_type is not None and self.subp.poll() is None:
                    self.subp.terminate()
                self.subp.stdin.close()
                try:
                    returncode = self.subp.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    self.subp.terminate()
                    try:
                        returncode = self.subp.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.subp.kill()
                        returncode = self.subp.wait(timeout=3)
            finally:
                self.subp.stdin.close()
                self.subp.stderr.close()
                self.tempdir_ctx.__exit__(exc_type, exc_val, exc_tb)
            if exc_type is None and (timed_out or returncode):
                raise RuntimeError('Native driver failed or timed out; status ' + str(returncode))

    import piped_subprocess
    piped_subprocess.PipedSubprocess = CheckedPipe
    driver = str(Path(__file__).with_name('fmha_backward_test.py'))
    sys.argv = [driver] + sys.argv[2:]
    runpy.run_path(driver, run_name='__main__')


def run_worker(command, env, timeout=600):
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, universal_newlines=True,
                               start_new_session=True)
    try:
        output, _ = process.communicate(timeout=timeout)
        return subprocess.CompletedProcess(command, process.returncode, output)
    except BaseException:
        # Only this worker's owned session, including its native child, is stopped.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
            try:
                process.communicate(timeout=5)
                if sig == signal.SIGKILL:
                    break
            except subprocess.TimeoutExpired:
                pass
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        raise
    finally:
        process.stdout.close()


def rejection_diagnostic(shape, output):
    _, _, dim, dtype, causal = shape
    # Standalone XFORMERS_CHECK prints the condition, not its explanatory string.
    # Match the exact failed eligibility guard, never an arbitrary native crash.
    if dtype != 'fp32':
        condition = 'kSupportsAtomicGradQ failed'
        message = 'Atomic dQ requires an enabled FP32 Sm80+ non-preload kernel'
    elif dim > 32:
        condition = 'p.head_dim <= 32 && p.head_dim_value <= 32 failed'
        message = 'Atomic dQ is currently limited to head dimensions <= 32'
    elif causal:
        condition = ('p.custom_mask_type == NoCustomMask && p.cu_seqlens_q_ptr == '
                     'nullptr && p.cu_seqlens_k_ptr == nullptr failed')
        message = 'Atomic dQ currently supports fixed-length non-causal attention'
    else:
        return False
    normalized = ' '.join(output.split())
    return condition in normalized or message in normalized


def check(executable, shape, enabled, expect_rejection=False):
    env = os.environ.copy()
    env['CUTLASS_FMHA_ATOMIC_DQ'] = '1' if enabled else '0'
    mq, mkv, dim, dtype, causal = shape
    command = [sys.executable, str(Path(__file__).resolve()), '--driver',
               executable, '1', str(mq), str(mkv), '2', str(dim), str(dim),
               dtype, str(causal)]
    result = run_worker(command, env)
    output = result.stdout
    passes = re.findall(r'(grad_(?:query|key|value)):\s+PASS', output)
    expected = {'grad_query', 'grad_key', 'grad_value'}
    if expect_rejection:
        if (not enabled or result.returncode <= 0 or passes
                or not rejection_diagnostic(shape, output)):
            raise AssertionError('Unsupported atomic-dQ request was not rejected:\n' + output)
    elif (result.returncode != 0 or len(passes) != 3 or set(passes) != expected
          or re.search(r'\b(?:FAIL|nan|inf)\b', output, re.I)):
        raise AssertionError('Native backward regression failed:\n' + output)
    print('PASS', 'atomic' if enabled else 'legacy', shape,
          'rejected' if expect_rejection else 'dq/dk/dv', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('example_exe')
    args = parser.parse_args()
    shapes = [(31, 31, 32, 'fp32', 0), (65, 129, 32, 'fp32', 0),
              (129, 65, 32, 'fp32', 0), (1009, 1009, 32, 'fp32', 0),
              (2048, 2048, 32, 'fp32', 0), (4096, 4096, 32, 'fp32', 0),
              (129, 129, 16, 'fp32', 0), (129, 129, 8, 'fp32', 0)]
    for shape in shapes:
        check(args.example_exe, shape, False)
        check(args.example_exe, shape, True)
    for shape in [(129, 129, 64, 'fp32', 0),
                  (129, 129, 32, 'fp32', 1),
                  (129, 129, 32, 'fp16', 0),
                  (129, 129, 32, 'bf16', 0)]:
        check(args.example_exe, shape, False)
        check(args.example_exe, shape, True, expect_rejection=True)
    print('ATOMIC_DQ_NATIVE_GATE_PASS', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--driver':
        run_driver()
    else:
        main()
