"""Explicit observed-action labels, separate from source generation instructions."""
ACTIONS={
 'open_hold':'The container starts fully closed. The adult opens its lid around the rear hinge, then keeps the lid open through the end.',
 'close_hold':'The container starts open. The adult closes its lid around the rear hinge, then keeps the lid closed through the end.',
 'open_close':'The container starts closed. The adult opens the lid around its rear hinge and then closes it again. The container is closed at the end.'}

def observed_control_prompt(action):
 if action not in ACTIONS:raise ValueError('Unsupported action label')
 return ('Create one continuous four-second photorealistic video. Video 1 supplies spatial bounding volumes, scale, depth, camera framing, support and motion. Replace the sphere and attached box volumes with one naturally seated adult behind the container. Image 1 supplies adult identity and clothing only. Replace the hollow hinged box with a realistic container using Image 2 for material and appearance only. Image 3 supplies tabletop material. Images are independent normalized appearance references. '+ACTIONS[action]+' Follow Video 1 for the exact motion, head path, occlusion and component trajectories. Generate natural hands and omitted limbs from the action. Fixed camera, fixed identities, no additional people or objects, no proxy blocks or proxy colors, no labels, no watermark, no audio.')
