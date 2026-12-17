"""Read public OakInk2 task-program JSON without executing annotation pickles."""
import ast
import json
import tarfile


def read_program(archive_path, sequence_id):
    """Return primitive entries with frame-index intervals, not timestamps."""
    if '/' in sequence_id or not sequence_id:
        raise ValueError('invalid sequence id')
    name = f'program/program_info/{sequence_id}.json'
    with tarfile.open(archive_path, 'r') as tar:
        member = tar.getmember(name)
        if not member.isfile() or member.size > 2_000_000:
            raise ValueError('invalid program entry')
        file = tar.extractfile(member)
        if file is None:
            raise ValueError('program entry unreadable')
        data = json.load(file)
    entries = []
    for key, item in data.items():
        _, bounds = ast.literal_eval(key)
        if len(bounds) != 2 or not all(isinstance(v, int) for v in bounds) or bounds[0] >= bounds[1]:
            raise ValueError('invalid source frame interval')
        entries.append({'start_frame': bounds[0], 'end_frame': bounds[1],
                        'primitive': item.get('primitive'), 'interaction_mode': item.get('interaction_mode')})
    return sorted(entries, key=lambda x: x['start_frame'])
