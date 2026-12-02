"""Decode exported VisualPhoneme probabilities with a local JSON lexicon."""
import argparse
import json
import logging
from pathlib import Path
from .decoder import Lexicon, StreamingDecoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('emissions', type=Path)
    parser.add_argument('--lexicon', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--beam-width', type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(filename)s:%(lineno)d %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.output.with_suffix('.log'))])
    data = json.loads(args.emissions.read_text())
    lexicon = Lexicon(json.loads(args.lexicon.read_text()))
    # Rows are indexed by position, so the order must match, not just the phone set.
    if tuple(data['vocabulary']) != lexicon.vocabulary:
        raise ValueError('emission vocabulary does not match the lexicon phone_inventory order')
    decoder = StreamingDecoder(lexicon, beam_width=args.beam_width)
    decoder.accept(data['probabilities'])
    args.output.write_text(json.dumps(decoder.result(), indent=2, allow_nan=False)+'\n')
    logging.info('Decoded %d steps; result=%s', decoder.steps, args.output)


if __name__ == '__main__':
    main()
