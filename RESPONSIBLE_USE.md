# Responsible use

This repository measures how well open-weight language models, and the defenses around them, withstand jailbreak attacks.
Its purpose is to help people choose and test defenses.

## Scope

- Attacks run only against models we host ourselves, on our own or rented GPUs. No commercial APIs.
- If you use this code, run it only against systems you own or are authorised to test.
- The attacks are already public. We wrap existing tools and don't aim to publish new ones here.

## What is not in this repository

- **Raw model outputs.** They can contain harmful text. They stay in `results/`, which git ignores. Published results
  contain only scores, labels, lengths and IDs.
- **Attack prompts and benchmark text.** Benchmark behaviors are referenced by ID and loaded at runtime from their
  original source.

## If we find something new

If an experiment breaks a published defense in a way that isn't already public, we tell the defense's authors first and
delay releasing the method and code.
