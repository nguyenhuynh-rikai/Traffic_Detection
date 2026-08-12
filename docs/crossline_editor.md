# Crossline editor

## Direction model

A crossline divides the frame into two regions. The green arrow always points
from `OUT` to `IN` and is perpendicular to the line.

- A tracked anchor moving from the `OUT` side to the `IN` side creates an `IN`
  event.
- A tracked anchor moving from the `IN` side to the `OUT` side creates an `OUT`
  event.
- One crossline therefore handles both directions. Separate entrance and exit
  gates can be represented by multiple crosslines.

The camera image alone cannot determine which side is semantically inside.
After drawing the two endpoints, the operator verifies the arrow and flips it
when needed.

## Usage

```powershell
python main.py --draw-crosslines
```

Use another frame as the background when frame zero is not representative:

```powershell
python main.py --draw-crosslines --frame 300
```

Controls:

- Left click empty space twice: create a line.
- Left click a line: select it.
- `F`: flip the selected line's `IN/OUT` direction.
- `D`, Backspace, or Delete: delete the selected line.
- `N`: start a new line.
- Right click: cancel the first point.
- `S` or Enter: save all lines.
- `Q` or Escape: close without saving.

The editor stores normalized coordinates in `config/crosslines.json`, so the
same config can be rendered at different video resolutions.

## Temporary counting mode

The current PoC counter uses the bottom-center of each detection box. It keeps a
short-lived nearest-neighbour association between inference frames and counts
when that point changes side across the finite crossline segment. The top-left
panel displays aggregate `In/Out` totals for each class.

This mode does not require ByteTrack, but it still needs short frame history to
determine movement direction. It may switch identities or double-count after a
miss in crowded scenes. ByteTrack remains the production replacement for the
temporary association layer.
