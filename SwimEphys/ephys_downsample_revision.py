"""
Downsample the ephys of a revision recording to the frame rate of the imaging.
Based on ephys_downsample.py (the swim detection function is the same code, only with one threshold per channel).

Differences to ephys_downsample.py:
  * the recording comes from Datalists/data_list_revision.csv (data_loc, save_dir), not from an old list
  * ephys_ch1 / ephys_ch2 of the table are the swim detection thresholds of the two swim channels,
    'F' = the channel was not used (it is not detected, and its swim power is zero)
  * the paths are joined properly (save_dir has no trailing slash)
  * swims that start after the last imaging volume are dropped (the ephys is recorded for longer than the imaging)
  * also saved at the imaging rate: the swim power without threshold (power1_frame, power2_frame: mean in the volume;
    power1_max_frame, power2_max_frame: maximum in the volume), the threshold in force
    (th1_frame, th2_frame) and mean / std / min / max of all channels of the file in every volume (channel_stats_frame)
  * KA_raw_swim.npz (fltCh1, fltCh2, swimStartIndT, swimEndIndT at 6 kHz; the other arrays of the detection are not kept) is only written with --save-raw
  * prints the checks that tell if the file is read right (number of camera triggers against the number of volumes, ...)

usage:  python ephys_downsample_revision.py 20261027 fish01 [output folder] [--save-raw] [--threshold 2.5 [--both-channels]]
"""
import csv
import os
import sys
from glob import glob

import numpy as np

from swim_ephys import load, ind2frame, ep2frame
from utils import wrap_data

CSV_PATH = '../Datalists/data_list_revision.csv'


def kickAssSwimDetect01(ch1, ch2, thre1, thre2):
    import numpy as np
    # print('processing channel data\n')
    ker = np.exp(-(np.arange(-60,61,1,'f4')**2)/(2*(20**2)));
    ker = ker / ker.sum()
    
    if ch1 is None:
        fltCh1 = np.zeros(ch2.shape)
        peaksIndT1 = np.array([])
    else:
        smch1 = np.convolve(ch1,ker,'same');
        pow1 = (ch1 - smch1)**2;
        fltCh1 = np.convolve(pow1,ker,'same');
        aa1 = np.diff(fltCh1);
        peaksT1 = (aa1[0:-1] > 0) * (aa1[1:] < 0);
        peaksIndT1 = np.argwhere(peaksT1>0).squeeze();
    
    if ch2 is None:
        fltCh2 = np.zeros(ch1.shape)
        peaksIndT2 = np.array([])
    else:    
        smch2 = np.convolve(ch2,ker,'same');
        pow2 = (ch2 - smch2)**2;
        fltCh2 = np.convolve(pow2,ker,'same');
        aa2 = np.diff(fltCh2);
        peaksT2 = (aa2[0:-1] > 0) * (aa2[1:] < 0);
        peaksIndT2 = np.argwhere(peaksT2>0).squeeze();


    x_ = np.arange(0,0.10001,0.00001);
    th1 = np.zeros(fltCh1.size,);
    th2 = np.zeros(fltCh2.size,);
    back1 = np.zeros(fltCh1.size,);
    back2= np.zeros(fltCh2.size,);

    if (len(fltCh1)<360000):
        d_=6000*1
    else:
        d_ = 6000*60;   #% 5 minutes threshold window

    last_i=0

    for i in np.arange(0,fltCh1.size-d_,d_):
        if ch1 is not None:
            peaksIndT1_ = np.argwhere(peaksT1[0:(i+d_)]>0).squeeze();
            a1,_ = np.histogram(fltCh1[peaksIndT1_], x_)
            a1=a1.astype('f4')
            mx1 = (np.argwhere(a1 == a1.max())).min()
            mn1_ind=np.argwhere(a1[0:mx1] < (a1[mx1]/200))
            if (mn1_ind.size>0):
                mn1=mn1_ind.max()
            else:
                mn1=0;
            th1[i:(i+d_+1)] = x_[mx1] + thre1*(x_[mx1]-x_[mn1]);
            back1[i:(i+d_+1)] = x_[mx1];
        
        if ch2 is not None:
            peaksIndT2_ = np.argwhere(peaksT2[0:(i+d_)]>0).squeeze();
            a2,_ = np.histogram(fltCh2[peaksIndT2_], x_)
            a2=a2.astype('f4')
            mx2 = (np.argwhere(a2 == a2.max())).min();
            mn2_ind=np.argwhere(a2[0:mx2] < (a2[mx2]/200))
            if (mn2_ind.size>0):
                mn2=mn2_ind.max()
            else:
                mn2=0;
            th2[i:(i+d_+1)] = x_[mx2] + thre2*(x_[mx2]-x_[mn2]);
            back2[i:(i+d_+1)] = x_[mx2] ;
        last_i=i

    th1[(last_i+d_+1):] = th1[last_i+d_];
    th2[(last_i+d_+1):] = th2[last_i+d_];
    back1[(last_i+d_+1):] = back1[last_i+d_] ;
    back2[(last_i+d_+1):] = back2[last_i+d_] ;


    # print('\nAssigning bursts and swims\n');
    
    burstBothT = np.zeros(fltCh1.size);
    burstT1=np.zeros(fltCh1.size);
    burstT2=np.zeros(fltCh1.size);
    
    if ch1 is None:
        burstIndT1 = np.array([])
    else:
        burstIndT1 = peaksIndT1[np.argwhere((fltCh1-th1)[peaksIndT1]>0).squeeze()];
        burstT1[burstIndT1]=1;
        burstBothT[burstIndT1] = 1;
    
    if ch2 is None:
        burstIndT2 = np.array([])
    else:    
        burstIndT2 = peaksIndT2[np.argwhere((fltCh2-th2)[peaksIndT2]>0).squeeze()];
        burstT2[burstIndT2]=1;
        burstBothT[burstIndT2] = 2;

    burstBothIndT = np.argwhere(burstBothT>0).squeeze();
    interSwims = np.diff(burstBothIndT);
    swimEndIndB = np.argwhere(interSwims > 600).squeeze();
    swimEndIndB = np.append(swimEndIndB,burstBothIndT.size-1)

    swimStartIndB=0;
    swimStartIndB = np.append(swimStartIndB,swimEndIndB[:-1]+1);
    nonSuperShort = np.argwhere(swimEndIndB != swimStartIndB).squeeze();

    swimEndIndB = swimEndIndB[nonSuperShort];
    swimStartIndB = swimStartIndB[nonSuperShort];

    # swimStartIndB is an index for burstBothIndT
    # burstBothIndT is an idex for time

    swimStartIndT = burstBothIndT[swimStartIndB];
    swimStartT = np.zeros(fltCh1.size);
    swimStartT[swimStartIndT] = 1;

    swimEndIndT = burstBothIndT[swimEndIndB];
    swimEndT = np.zeros(fltCh1.size);
    swimEndT[swimEndIndT] = 1;

    swimdata=dict();
    swimdata['fltCh1']=fltCh1.astype('f4')
    swimdata['fltCh2']=fltCh2.astype('f4')
    swimdata['back1']=back1.astype('f4')
    swimdata['back2']=back2.astype('f4')
    swimdata['th1']=th1.astype('f4')
    swimdata['th2']=th2.astype('f4')
    swimdata['burstBothT']=burstBothT
    swimdata['burstBothIndT']=burstBothIndT
    swimdata['burstIndT1']= burstIndT1
    swimdata['burstIndT2']= burstIndT2
    swimdata['swimStartIndB']= swimStartIndB
    swimdata['swimEndIndB']= swimEndIndB
    swimdata['swimStartIndT']= swimStartIndT
    swimdata['swimEndIndT']= swimEndIndT
    swimdata['swimStartT']= swimStartT
    swimdata['swimEndT']= swimEndT

    return swimdata


def read_row(date, fish):
    with open(CSV_PATH, newline='') as f:
        for row in csv.DictReader(f):
            if row['date'] == str(date) and row['fish'] == fish:
                return row
    raise ValueError(f'{date} {fish} is not in {CSV_PATH}')


def threshold_of(text):
    """'F' (or empty) = channel not used -> None, otherwise the threshold for the swim detection."""
    return None if text.strip() in ('F', '') else float(text)


def downsample_ephys(data_loc, thre1, thre2):
    """Returns the arrays of KA_ephys.npz, the raw swim detection, and a few numbers for checking."""
    ephys_dir = data_loc + '/ephys/'
    if len(glob(ephys_dir + '/*.10chFlt')) == 1:
        fileContent_ = load(glob(ephys_dir + '/*.10chFlt')[0])
        all_channels = fileContent_
    elif len(glob(ephys_dir + '/*.13chFlt')) == 1:
        fileContent_ = load(glob(ephys_dir + '/*.13chFlt')[0], num_channels=13)
        all_channels = fileContent_                # all 13 channels, to be summarised per volume below
        chn = np.ones(13).astype('bool')
        chn[3:6] = False                       # channels 3, 4, 5 of the 13 are not used (about -0.02 V)
        fileContent_ = fileContent_[chn]
    else:
        raise FileNotFoundError('check ephys file existence in :' + ephys_dir)

    camtrig = fileContent_[2]
    ch1 = fileContent_[0] if thre1 is not None else None
    ch2 = fileContent_[1] if thre2 is not None else None
    swimdata = kickAssSwimDetect01(ch1, ch2, thre1, thre2)

    fltCh1, fltCh2 = swimdata['fltCh1'], swimdata['fltCh2']
    th1, th2 = swimdata['th1'], swimdata['th2']
    # one swim only: the detection returns a single number (squeeze), not an array
    swimStartIndT, swimEndIndT = np.atleast_1d(swimdata['swimStartIndT']), np.atleast_1d(swimdata['swimEndIndT'])
    swimdata['swimStartIndT'], swimdata['swimEndIndT'] = swimStartIndT, swimEndIndT

    indx = ep2frame(camtrig, thres=3.8)       # sample of every camera trigger = start of every volume
    # triggers after a long pause are not imaging volumes (20261110 fish00: 10 extra triggers 509 s after the last volume): keep the triggers before the pause
    pause = np.where(np.diff(indx) > 10 * np.median(np.diff(indx)))[0]
    if len(pause) > 0:
        print(f'camera trigger pause of {np.diff(indx)[pause[0]] / 6000:.0f} s after trigger {pause[0] + 1}: the {len(indx) - pause[0] - 1} later triggers are not used')
        indx = indx[:pause[0] + 1]
    starts_frame = ind2frame(swimStartIndT, indx)
    stops_frame = ind2frame(swimEndIndT, indx)
    swim_t_frame = np.vstack([starts_frame, stops_frame])
    # the ephys goes on after the imaging has stopped: swims that start after the last volume are not part of the imaging
    swim_t_frame = swim_t_frame[:, swim_t_frame[0] < len(indx)]

    l_power_norm = np.clip(fltCh1 - th1, 0, np.inf)
    r_power_norm = np.clip(fltCh2 - th2, 0, np.inf)

    frame_len = np.min(np.unique(indx[1:] - indx[:-1]))
    lswim_frame = np.nanmean(wrap_data(l_power_norm * 10000, indx, frame_len), axis=0)
    rswim_frame = np.nanmean(wrap_data(r_power_norm * 10000, indx, frame_len), axis=0)
    epoch_frame = np.nanmedian(wrap_data(fileContent_[5], indx, frame_len), axis=0).astype('int')
    pulse_frame = np.rint(np.nanmedian(wrap_data(fileContent_[8], indx, frame_len), axis=0) * 100).astype('int')
    probe_amp = np.unique(pulse_frame[(epoch_frame % 5 == 3) & (pulse_frame > 0)])
    visu_frame = np.nanmean(wrap_data(fileContent_[3], indx, frame_len), axis=0)
    visu_frame_ = visu_frame.copy()
    visu_frame_[visu_frame_ < 0] = 0

    # swim power WITHOUT the threshold (to judge the threshold), and the threshold in force, at the imaging rate (same units as lswim_frame)
    per_frame1, per_frame2 = wrap_data(fltCh1 * 10000, indx, frame_len), wrap_data(fltCh2 * 10000, indx, frame_len)
    power1_frame, power2_frame = np.nanmean(per_frame1, axis=0), np.nanmean(per_frame2, axis=0)
    power1_max_frame, power2_max_frame = np.nanmax(per_frame1, axis=0), np.nanmax(per_frame2, axis=0)   # a burst is shorter than a volume: the maximum shows it
    th1_frame = np.nanmean(wrap_data(th1 * 10000, indx, frame_len), axis=0)
    th2_frame = np.nanmean(wrap_data(th2 * 10000, indx, frame_len), axis=0)
    # every channel of the file: mean, standard deviation, minimum and maximum within each volume (not the raw data)
    channel_stats_frame = np.zeros((4, len(all_channels), len(indx)), dtype='float32')
    for channel, signal in enumerate(all_channels):
        per_frame = wrap_data(signal, indx, frame_len)
        channel_stats_frame[:, channel] = [np.nanmean(per_frame, axis=0), np.nanstd(per_frame, axis=0),
                                           np.nanmin(per_frame, axis=0), np.nanmax(per_frame, axis=0)]

    ka_ephys = dict(probe_amp=probe_amp, swim_t_frame=swim_t_frame, epoch_frame=epoch_frame, lswim_frame=lswim_frame,
                    rswim_frame=rswim_frame, pulse_frame=pulse_frame, visu_frame=visu_frame, visu_frame_=visu_frame_,
                    camera_trigger_sample=indx, power1_frame=power1_frame, power2_frame=power2_frame, power1_max_frame=power1_max_frame,
                    power2_max_frame=power2_max_frame, th1_frame=th1_frame,
                    th2_frame=th2_frame, channel_stats_frame=channel_stats_frame)
    checks = dict(n_samples=fileContent_.shape[1], n_triggers=len(indx), trigger_interval_samples=np.unique(indx[1:] - indx[:-1]),
                  first_trigger_sample=indx[0], n_swims=swim_t_frame.shape[1], epochs=np.unique(epoch_frame))
    return ka_ephys, swimdata, checks


if __name__ == '__main__':
    date, fish = sys.argv[1], sys.argv[2]
    save_raw = '--save-raw' in sys.argv
    override = float(sys.argv[sys.argv.index('--threshold') + 1]) if '--threshold' in sys.argv else None   # replaces the thresholds of the table
    arguments = [a for a in sys.argv[3:] if not a.startswith('--') and a != str(override)]
    row = read_row(date, fish)
    out_dir = arguments[0] if arguments else row['save_dir']
    os.makedirs(out_dir, exist_ok=True)
    thre1, thre2 = threshold_of(row['ephys_ch1']), threshold_of(row['ephys_ch2'])
    if override is not None:
        if '--both-channels' in sys.argv:         # both channels, also the ones marked 'F' in the table (the online swim detection used both)
            thre1 = thre2 = override
        else:                                     # a channel that is not used in the table ('F') stays unused
            thre1 = None if thre1 is None else override
            thre2 = None if thre2 is None else override
    print(f'{date} {fish}: thresholds channel 1 = {thre1}, channel 2 = {thre2}')

    ka_ephys, swimdata, checks = downsample_ephys(row['data_loc'], thre1, thre2)
    n_volumes = len(glob(row['data_loc'] + '/im_CM0/TM*_CM0_CHN00.h5'))
    print(f"ephys samples {checks['n_samples']}, camera triggers {checks['n_triggers']}, imaging volumes {n_volumes}")
    print('interval between triggers (samples):', checks['trigger_interval_samples'], ' first trigger at sample', checks['first_trigger_sample'])
    print('swims detected:', checks['n_swims'], ' epochs in the recording:', checks['epochs'])

    np.savez(os.path.join(out_dir, 'KA_ephys.npz'), **ka_ephys)
    if save_raw:
        # only what is needed from the detection, at the recording rate of the ephys (6 kHz): the smoothed swim power of both channels
        # and the sample of the start / end of every detected swim (a channel that is not used is all zeros)
        np.savez_compressed(os.path.join(out_dir, 'KA_raw_swim.npz'), fltCh1=swimdata['fltCh1'], fltCh2=swimdata['fltCh2'],
                            swimStartIndT=swimdata['swimStartIndT'], swimEndIndT=swimdata['swimEndIndT'])
    print('saved to', out_dir)
