"""Turn command-line placement options into backbone arguments.

Layer indices are 0-indexed and ranges are inclusive. For a backbone with L
layers and STRAP boundary b (``strap_boundary`` in the config):

    strap    : spatial adapters in layers [0, b-1], temporal adapters in [b, L-1]
    uniform  : temporal adapters in every layer [0, L-1] (conventional placement)
    custom   : any ranges given with --spatial-layers / --temporal-layers
"""
from .adapters_registry import TEMPORAL_ADAPTERS


def add_placement_args(parser):
    group = parser.add_argument_group('adapter placement')
    group.add_argument('--adapter', choices=TEMPORAL_ADAPTERS, default=None,
                       help='temporal adapter (default: value in the config)')
    group.add_argument('--placement', choices=['strap', 'uniform'], default='strap',
                       help='strap: spatial adapters before the boundary, temporal after it; '
                            'uniform: temporal adapters in every layer')
    group.add_argument('--strap-boundary', type=int, default=None,
                       help='number of leading layers with spatial adapters '
                            '(default: strap_boundary in the config)')
    group.add_argument('--spatial-layers', type=_range_or_none, default=None, metavar='START-END|none',
                       help='custom inclusive range of layers with spatial adapters, e.g. 0-5')
    group.add_argument('--temporal-layers', type=_range_or_none, default=None, metavar='START-END|none',
                       help='custom inclusive range of layers with temporal adapters, e.g. 6-11')
    return parser


def _range_or_none(value):
    if value.lower() == 'none':
        return 'none'
    start, end = value.split('-')
    return int(start), int(end)


def apply_placement(config, args):
    """Write temporal adapter type and layer ranges into ``config.model.backbone``.

    Returns a short human-readable tag such as ``m2clip_6S-6T``.
    """
    backbone = config.model.backbone
    if args.adapter is not None:
        backbone.temporal_adapter = args.adapter
    num_layers = config.num_layers

    if args.placement == 'strap':
        b = args.strap_boundary if args.strap_boundary is not None else config.strap_boundary
        assert 0 <= b <= num_layers, f'invalid STRAP boundary {b} for {num_layers} layers'
        spatial = (0, b - 1) if b > 0 else None
        temporal = (b, num_layers - 1) if b < num_layers else None
    else:
        spatial, temporal = None, (0, num_layers - 1)

    # Custom ranges override the preset.
    if args.spatial_layers is not None:
        spatial = None if args.spatial_layers == 'none' else args.spatial_layers
    if args.temporal_layers is not None:
        temporal = None if args.temporal_layers == 'none' else args.temporal_layers

    backbone.spatial_start, backbone.spatial_end = spatial if spatial else (None, None)
    backbone.temporal_start, backbone.temporal_end = temporal if temporal else (None, None)

    n_s = 0 if spatial is None else spatial[1] - spatial[0] + 1
    n_t = 0 if temporal is None else temporal[1] - temporal[0] + 1
    return f'{backbone.temporal_adapter}_{n_s}S-{n_t}T'
