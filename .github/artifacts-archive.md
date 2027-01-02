Workflow artifacts moved here by archive-artifacts.yml, so that they outlive the artifacts' retention.
Each zip is the artifact as GitHub serves it.

- `checkpoint-run52222219912.zip`: build/train of the own-g2p-fine-v1 training (last round), with best.pt
  (the weights of own-g2p-fine-v1), state.pt (last step, optimizer), config.json, vocab.txt, labels.txt and
  readings.json. Fine-tune from it with train.yml's init_checkpoint = `<this release tag>/checkpoint-run52222219912.zip`.
- `checkpoint-run53095884180.zip`: build/train of the own-g2p-fine-v3b training (v1 fine-tuned on the surname
  sentences of g2p/names.py, no silver). own-g2p-fine-v3b was exported from the last step (state.pt); best.pt
  holds the starting v1 weights, since the dev set of that training had no surname sentences. Fine-tune from it
  with init_checkpoint = `<this release tag>/checkpoint-run53095884180.zip` and init_from = last.
- `checkpoint-run53224986261.zip`: build/train of the own-g2p-fine-v3d training (v1 fine-tuned on the surname
  sentences of g2p/names.py and the place-name sentences of g2p/places.py, no silver). own-g2p-fine-v3d was
  exported from the last step, which was also the best dev step, so best.pt and state.pt hold the same weights.
  Fine-tune from it with init_checkpoint = `<this release tag>/checkpoint-run53224986261.zip`.
