"""replay_gate_check.py — offline action-stream validation via EefDeltaController (M4, §4.2).

Streams recorded human sessions + synthetic policy action streams through the gello
EefDeltaController offline (no robot), reporting hold/reject rates — a pre-hardware gate
that the 7D action streams are physically admissible through the clutch/IK.

TODO(M4): drive EefDeltaController with action streams; report hold/reject rates.
"""

def main() -> None:
    raise NotImplementedError("TODO(M4): replay gate check (see module docstring)")

if __name__ == "__main__":
    main()
