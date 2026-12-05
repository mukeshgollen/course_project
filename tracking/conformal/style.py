"""Plot styling shared by the figures and animations."""
import matplotlib
matplotlib.use('Agg')

# method key: (label, colour, marker, line style)
STYLES = {
    'nominal':      ('Calibrated at nominal', '#f47230', 's', '--'),
    'recalibrated': ('Recalibrated, all ages pooled', '#00b894', '^', '-.'),
    'fixed':        ('CM-CRC', '#257de0', 'o', '-'),
    'scaled':       ('CM-CRC, scaled by forecast spread', '#6a4ce2', 'D', ':'),
}


def tidy(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=0.2)
