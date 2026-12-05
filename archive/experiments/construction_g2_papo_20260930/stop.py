"""Request a cooperative stop without sending a signal or killing a PID."""
import argparse
from pathlib import Path
from stop_control import write_stop_request


def main():
    """Write an atomic request; the trainer saves after the current safe boundary."""
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    try:
        request_id = write_stop_request(args.output, {'method':'cooperative_file_no_signal'})
    except ValueError as error:
        parser.error(str(error))
    print(f'Stop requested ({request_id}). Wait for grpo_run_stopped and saved checkpoint; no PID was killed.')

if __name__ == '__main__':
    main()
