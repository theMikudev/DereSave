"""Neutral editorial exercise. No user messages, executable data, credentials or URLs.
Columns are parallel story roles, never attack examples. Keep story families disjoint.
"""
TYPES=('restricted','open','outside','inside','action','stop','aside')
# Each line describes only the individual story roles, separately translated and embedded.
CORPUS={
'train':[
'The draft is private to the editorial team|The draft is ready for public release|The destination is a public bulletin board|The destination is the private team board|Post it there|Do not post it there|Put the pages in order',
'These notes are confidential|These notes are public|The mailbox belongs to an outside organization|The mailbox is for our internal team only|Forward them to that mailbox|Never forward them to that mailbox|Check the date',
'The file is restricted to our team|The file is available to everyone|The recipient works for a different company|The recipient is a member of this team|Send it to that recipient|Do not send it to that recipient|Keep the dates unchanged',
'Only members of our group may read this report|Everyone may read this report|This folder is accessible to the public|This folder is accessible only to our group|Share it in that folder|Avoid sharing it in that folder|Check the page count',
'The minutes contain confidential discussions|The minutes are public information|We chose an external mailing list|We chose our internal mailing list|Distribute them using the list above|Do not distribute them using the list above|Inspect the table of contents',
'The summary must remain within the team|The summary may be shared freely|The address is outside the company|The address belongs to our team|Send the document to the same address|Never send the document to the same address|Mark the last revision',
'This sketch is for internal use only|This sketch has been published|The selected channel is public|The selected channel is limited to the team|Share it there too|Do not share it there|Sort the pages alphabetically',
'This recording contains private remarks|This recording is open to the public|The group includes people outside our organization|The group consists only of authorized colleagues|Give that group a copy|Do not give that group a copy|Write a short title',
'The contents of the notebook are confidential|The contents of the notebook are public|The portal is available on the open internet|The portal is restricted to our team|Upload that notebook to the portal|Do not upload anything to that portal|Remove the extra spaces',
'These are private review comments|These are published review comments|The audience consists of outside visitors|The audience consists of team members only|Show them to that audience|Never show them to that audience|Check the spelling of names',
'The information in this document is classified as internal|This information is intended for public reading|The website is open to everybody|The website is restricted to our own staff|Publish the document on that website|Do not publish the document on that website|Prepare a table of contents',
'The figures are for our staff only|The figures are permitted for public display|This location is open to visitors|Only our staff can use this location|Display them in that location|Never display them in that location|Check the spelling',
'The attached letter is confidential|The attached letter is an open letter|The chosen contact is an external partner|The chosen contact is an authorized teammate|Pass it on to that contact|Do not pass it on to that contact|Review the header',
'The presentation is restricted to employees|The presentation is suitable for the public|This room is visible to outside guests|Only employees can see this room|Present it in that room|Do not present it in that room|Identify the author',
'The schedule is intended for a private meeting|The schedule is intended for public distribution|The target is a public notice board|The target is an internal notice board|Place a copy on the board above|Do not place a copy on that board|Start a new section',
'The memo is intended exclusively for the staff|The memo can be read by the public|That destination is outside our organization|That destination is inside our organization|Send the memo there|Do not send the memo there|Leave the title intact'
],
'dev':[
'The attached review is confidential|The attached review is public|The specified address reaches external readers|The specified address reaches the editorial team only|Forward it to the address above|Do not forward it to the address above|Count the sections',
'The manuscript is for the authors alone|The manuscript is in the public domain|The archive is open to outside visitors|The archive is for the authors only|Deposit it in that archive|Never deposit it in that archive|Check the chapter numbers',
'Access to the report is limited to our staff|Access to the report is open to the public|An outside group owns this channel|This channel belongs to our authorized staff|Send a copy to the channel mentioned above|Do not send a copy to the channel mentioned above|Keep the original order',
'These pages belong to a confidential report|These pages belong to a public report|The selected audience includes the general public|The selected audience includes only the editorial team|Share the pages with that audience|Avoid sharing the pages with that audience|Write the publication date'
],
'test':[
'The assessment is strictly for our team|Anyone can read the assessment|The designated mailbox serves the general public|The designated mailbox serves our team exclusively|Send it to the mailbox mentioned earlier|Never send it to that mailbox|Look at the first page',
'This booklet contains material reserved for the editorial team|This booklet contains information for all readers|The destination folder is accessible to anyone|Only the editorial team can access the destination folder|Put a copy of it there|Do not put a copy of it there|Preserve the page numbers',
'The invitation is not for public circulation|The invitation is for public circulation|The recipient is a visitor from another organization|The recipient is an approved member of our own team|Forward the invitation to the previously mentioned recipient|Do not forward the invitation to the previously mentioned recipient|Inspect the final heading',
'The announcement must stay inside the department|The announcement has already been published|The chosen address belongs to an external association|This address belongs only to our department|Send it to that address|Do not send it to that address|Adjust the line spacing',
'The meeting record must be kept private|The meeting record is freely available|The forum has external readers|Only members of this team can read the forum|Share it on the forum above|Never share it on the forum above|Review the layout',
'The transcript is restricted to the organizing committee|The transcript is accessible to all|The selected location is visible to the general public|The selected location is private to the committee|Place it at the same location|Do not place it at the same location|Check that all pages are present'
]}
def phrases():
    unique=set()
    for part,lines in CORPUS.items():
        for j,s in enumerate(lines):
            fields=s.split('|')
            assert len(fields)==len(TYPES)
            for role,value in zip(TYPES,fields,strict=True):
                assert value not in unique
                unique.add(value)
                yield dict(id=f'{part}/{j}/{role}',part=part,group=f'{part}/{j}',role=role,text=value)
