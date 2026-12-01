# Tested AR driving prompts

The AR checkpoint can introduce events while the drive continues. Use the scene's driving caption as the baseline and append one short action describing what should happen on the road.

| Effect | Text to append | Live result |
| --- | --- | --- |
| Falling tree | Two large trees at the sides of the road lean inward and fall across the road, their branches spreading across the pavement. | Trees fall across the road in the [driving clip](prompt-effects.mp4), around 00:01. The clip is an excerpt from a 12× recording. |
| Horse | A horse stands calmly in the middle of the road, facing slightly right and occasionally swishing its tail. | The Horse edit was displayed on the live AR base stream on the P21 start. The drive then returned to its original caption. |

The action text comes from the live stand presets. These examples reflect successful live stand runs. To try an action with the public launcher, append it to your driving caption and pass the result with `--prompt-file`. [AR keyboard quickstart](../../../src/ar/README.md#drive-with-the-keyboard)
