"""Category proxies in entity-local coordinates: x along length, y up, z lateral.

Each template names the landmarks and contacts the annotator is asked for and
maps them to fixed local points; landmark_weight lowers points on parts that move
against the body. Sides are named near/far in the image and are
resolved to the object's own left/right from geometry by the compiler.
"""

VEHICLE = dict(
    front_axis="-x", physical_front=True, size_ratio=[1, .46, .49],
    size_evidence="Passenger-vehicle class proportions; length follows the observed silhouette.",
    parts=[dict(id="body", center=[0, .105, 0], size=[.99, .76, .93]),
           dict(id="front_negative", center=[-.32, -.313, -.36], size=[.195, .37, .25]),
           dict(id="front_positive", center=[-.32, -.313, .36], size=[.195, .37, .25]),
           dict(id="rear_negative", center=[.32, -.313, -.36], size=[.195, .37, .25]),
           dict(id="rear_positive", center=[.32, -.313, .36], size=[.195, .37, .25])],
    # (x, y, |z|); the sign of z comes from the resolved side.
    sided_landmarks=dict(front_hub=[-.32, -.3, .48], rear_hub=[.32, -.3, .48],
                         roof_front=[-.04, .46, .4], roof_rear=[.37, .46, .4]),
    landmarks={},
    sided_contacts=dict(front_wheel="front", rear_wheel="rear"),
    contacts={}, contact_patch=[.25, .5], grounded=True)

BICYCLE_RIDER = dict(
    front_axis="+x", physical_front=True, size_ratio=[1, 1.05, .25],
    size_evidence="Wheelbase and seated rider establish the side-on envelope of bicycle plus rider.",
    parts=[dict(id="leading_wheel_volume", center=[.33, -.34, 0], size=[.27, .28, .55]),
           dict(id="trailing_wheel_volume", center=[-.33, -.34, 0], size=[.27, .28, .55]),
           dict(id="bike_frame_volume", center=[0, -.095, 0], size=[.74, .25, .45]),
           dict(id="rider_upper_volume", center=[.14, .22, 0], size=[.34, .54, .83])],
    sided_landmarks={},
    landmarks=dict(leading_hub=[.33, -.34, 0], trailing_hub=[-.33, -.34, 0],
                   handlebar=[.22, -.015, 0], saddle=[-.1, -.08, 0], crank_center=[0, -.3, 0],
                   rider_hip=[-.19, .155, 0], helmet=[.1, .45, 0]),
    # Points on the rider move against the frame (standing, leaning): they guide pitch
    # with a lower weight and do not count toward the rigid points a key needs.
    landmark_weight=dict(rider_hip=.6, helmet=.4),
    sided_contacts={},
    contacts=dict(leading_wheel="leading_wheel_volume", trailing_wheel="trailing_wheel_volume"),
    contact_patch=[.25, .5],
    # Thin spokes and tires are often left out of the instance mask, so hub
    # points are accepted a little further outside the mask box.
    mask_pad=dict(leading_hub=.5, trailing_hub=.5),
    grounded=False)

CORNER_CODES = {"p": .5, "n": -.5}


def generic_template(entity):
    """Upright box from planner proportions; landmarks are its eight named corners."""
    ratio = entity.get("proportions") or [1., 1., 1.]
    corners = {f"corner_{x}{y}{z}": [CORNER_CODES[x], CORNER_CODES[y], CORNER_CODES[z]]
               for x in "pn" for y in "pn" for z in "pn"}
    return dict(front_axis="+x", size_ratio=list(ratio),
                size_evidence="Planner relative proportions of the object's upright bounding box.",
                parts=[dict(id="body", center=[0, 0, 0], size=[1, 1, 1])],
                sided_landmarks={}, landmarks=corners, sided_contacts={},
                contacts=dict(bottom="body"), grounded=bool(entity.get("upright")),
                upright=bool(entity.get("upright")))


def template_for(category, entity=None):
    if category == "generic":
        return generic_template(entity or {})
    return TEMPLATES.get(category)


TEMPLATES = dict(vehicle=VEHICLE, bicycle_rider=BICYCLE_RIDER)
HUMAN_LANDMARKS = ("head", "waist", "knee", "ankle")
CATEGORIES = ("vehicle", "bicycle_rider", "person", "generic")

VOCABULARY = """Entity categories and support surface IDs are listed in the context.
For category vehicle use exactly these landmark part_ids wherever the point is visible:
front_hub_near, rear_hub_near, front_hub_far, rear_hub_far (wheel hub centers);
roof_front_near, roof_rear_near, roof_front_far, roof_rear_far (roof_front is the top
corner of the windshield where it meets the roof, roof_rear is the rear top corner of
the roof above the rear window). front and rear are the vehicle's own ends. near is
the flank of the vehicle facing the camera in that image and far is the opposite
flank. Mark at least four of these in every supplied crop of the vehicle when
visible, with a point on each. Vehicle contact part_ids are front_wheel_near,
rear_wheel_near, front_wheel_far, rear_wheel_far, with the point where that tire
meets the ground.
For category bicycle_rider use landmark part_ids leading_hub, trailing_hub (wheel hub
centers in the direction of travel), handlebar (center of the handlebar), saddle (top of
the seat), crank_center (the axle where both pedal cranks meet the frame), rider_hip and
helmet (top of the rider's head or helmet), with a point on each visible one in every
supplied crop; mark at least four. Contact part_ids are leading_wheel and
trailing_wheel. Report a contact only in images where that tire visibly touches the
ground, and omit it while the wheel is airborne or hidden.
For category person use landmark part_ids head (top of the head), waist (middle of the
hips), knee (the knee of the leg nearer the camera) and ankle (that leg's ankle), each
with a point in every supplied crop of the person where it is visible; omit hidden
ones. Also add one observation per crop with kind "facing", part_id "body", a point at
the chest and "facing_deg": the direction the body faces, 0 toward the camera, 90 toward
image right, -90 toward image left, 180 away from the camera.
For category generic use landmark part_ids corner_XYZ for the visible corners of the
object's upright bounding box: X is p or n for the two ends of its longest horizontal
side (p is the end that leads when it moves, otherwise its image-right end in its first
crop, and keep that physical end across all crops), Y is p for top and n for bottom, Z
is p or n for the two ends of the remaining side (p is the side facing the camera in its
first crop, and keep it). Mark at least four visible corners per crop.
Static structures are listed in the context with their kind. On every full-frame
overview where a structure of kind wall or surface is visible, add kind "region" with
entity_id and part_id both the structure id and a polygon tracing its visible surface
(for a surface, its outline in the image). For a
structure of kind object, add kind "corner" with entity_id the structure id, part_id
corner_XYZ named as for generic objects (p of X is its image-right end, p of Z its side
facing the camera) and a point, for each of its box corners that is visible or that
lies outside the image: a corner past the border is given at its estimated position
beyond [0,1] (for example a column that leaves the top of the frame has its top corners
above 0), never on the border itself. Mark the same
structure corners on at least two overviews. For an object with repeat (a row of poles
or posts), the corners are those of the box around the whole row.
Use the listed support surface IDs as part_id for support polygons and as
related_surface for contacts.
When another object hides part of a selected entity in an overview image, add one
observation with kind "extent" and part_id "whole" on that overview, whose box_xyxy
encloses the complete entity including the hidden part."""


def landmark_local(category, part_id, near_sign, entity=None):
    """Local point of a canonical landmark, or None for an unknown name."""
    template = template_for(category, entity)
    if not template:
        return None
    if part_id in template["landmarks"]:
        return list(template["landmarks"][part_id])
    base, _, side = part_id.rpartition("_")
    if base in template["sided_landmarks"] and side in ("near", "far") and near_sign:
        x, y, z = template["sided_landmarks"][base]
        return [x, y, z * near_sign * (1 if side == "near" else -1)]
    return None


def contact_part(category, part_id, near_sign, entity=None):
    template = template_for(category, entity)
    if not template:
        return None
    if part_id in template["contacts"]:
        return template["contacts"][part_id]
    base, _, side = part_id.rpartition("_")
    if base in template["sided_contacts"] and side in ("near", "far") and near_sign:
        sign = near_sign * (1 if side == "near" else -1)
        return template["sided_contacts"][base] + ("_positive" if sign > 0 else "_negative")
    return None
